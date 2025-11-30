import torch
import numpy as np
from typing import Union


def _warp_texture_by_pitch(
    texture: torch.Tensor,
    pitch_ratio: torch.Tensor,
    sample_rate: int = 22050,
    hop_length: int = 512,
    n_fft: int = 2048
) -> torch.Tensor:
    """
    根据人声音调变化来变换猫叫声纹理，使转换后的音频听起来像是猫在说人话。
    
    参数:
        texture: 基础猫叫声纹理，形状为 (channels, samples) 或 (samples,)
        pitch_ratio: 音调变化比例，形状为 (frames,) 或 (channels, frames)
                     值 > 1.0 表示音调升高，值 < 1.0 表示音调降低
        sample_rate: 采样率，默认 22050 Hz
        hop_length: STFT 的跳跃长度，默认 512
        n_fft: FFT 窗口大小，默认 2048
    
    返回:
        变换后的音频，形状与 texture 相同
    """
    # 确保 texture 是 2D (channels, samples)
    if texture.dim() == 1:
        texture = texture.unsqueeze(0)
        squeeze_output = True
    else:
        squeeze_output = False
    
    # 确保 pitch_ratio 是 2D (channels, frames)
    if pitch_ratio.dim() == 1:
        pitch_ratio = pitch_ratio.unsqueeze(0)
    
    # 如果 pitch_ratio 只有一个通道，广播到所有通道
    if pitch_ratio.shape[0] == 1 and texture.shape[0] > 1:
        pitch_ratio = pitch_ratio.repeat(texture.shape[0], 1)
    
    # 确保 pitch_ratio 和 texture 的通道数匹配
    if pitch_ratio.shape[0] != texture.shape[0]:
        if pitch_ratio.shape[0] == 1:
            pitch_ratio = pitch_ratio.repeat(texture.shape[0], 1)
        else:
            raise ValueError(f"pitch_ratio 通道数 ({pitch_ratio.shape[0]}) 与 texture 通道数 ({texture.shape[0]}) 不匹配")
    
    device = texture.device
    dtype = texture.dtype
    
    # 处理每个通道
    warped_channels = []
    for ch in range(texture.shape[0]):
        audio = texture[ch]
        pitch_ratios = pitch_ratio[ch]
        
        # 使用相位声码器进行音调变换
        warped_audio = _pitch_shift_phase_vocoder(
            audio, pitch_ratios, sample_rate, hop_length, n_fft
        )
        warped_channels.append(warped_audio)
    
    result = torch.stack(warped_channels, dim=0)
    
    # 如果输入是 1D，输出也应该是 1D
    if squeeze_output:
        result = result.squeeze(0)
    
    return result


def _pitch_shift_phase_vocoder(
    audio: torch.Tensor,
    pitch_ratios: torch.Tensor,
    sample_rate: int,
    hop_length: int,
    n_fft: int
) -> torch.Tensor:
    """
    使用相位声码器进行音调变换。
    
    参数:
        audio: 输入音频，形状为 (samples,)
        pitch_ratios: 每个时间帧的音调比例，形状为 (frames,)
        sample_rate: 采样率
        hop_length: STFT 跳跃长度
        n_fft: FFT 窗口大小
    
    返回:
        变换后的音频，形状为 (samples,)
    """
    device = audio.device
    dtype = audio.dtype
    
    # 计算 STFT
    stft = torch.stft(
        audio,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=torch.hann_window(n_fft, device=device),
        return_complex=True,
        normalized=False
    )
    
    # stft 形状: (freq_bins, time_frames)
    magnitude = torch.abs(stft)
    phase = torch.angle(stft)
    
    # 确保 pitch_ratios 的长度与时间帧数匹配
    n_frames = stft.shape[1]
    if pitch_ratios.shape[0] != n_frames:
        # 使用插值来匹配长度
        pitch_ratios = _interpolate_pitch_ratios(pitch_ratios, n_frames)
    
    freq_bins = magnitude.shape[0]
    
    # 对每个时间帧应用音调变换
    warped_magnitude = torch.zeros_like(magnitude)
    warped_phase = torch.zeros_like(phase)
    
    # 频率轴：每个 bin 对应的频率
    freq_axis = torch.arange(freq_bins, device=device, dtype=dtype)
    
    for t in range(n_frames):
        ratio = pitch_ratios[t].item()
        
        # 计算源频率索引：对于输出频率 f，需要从输入频率 f/ratio 获取
        # 当 ratio > 1 (音调升高) 时，f/ratio < f，所以从更低频率获取
        # 当 ratio < 1 (音调降低) 时，f/ratio > f，所以从更高频率获取
        source_freq_bins = freq_axis / ratio
        
        # 限制在有效范围内
        valid_mask = (source_freq_bins >= 0) & (source_freq_bins < freq_bins)
        
        # 使用线性插值来重新映射频率
        for f in range(freq_bins):
            if not valid_mask[f]:
                continue
            
            source_bin = source_freq_bins[f].item()
            
            # 找到最接近的整数索引
            lower_bin = int(np.floor(source_bin))
            upper_bin = int(np.ceil(source_bin))
            
            # 确保索引在有效范围内
            lower_bin = max(0, min(lower_bin, freq_bins - 1))
            upper_bin = max(0, min(upper_bin, freq_bins - 1))
            
            if lower_bin == upper_bin:
                warped_magnitude[f, t] = magnitude[lower_bin, t]
                warped_phase[f, t] = phase[lower_bin, t]
            else:
                alpha = source_bin - lower_bin
                # 幅度线性插值
                warped_magnitude[f, t] = (
                    (1 - alpha) * magnitude[lower_bin, t] +
                    alpha * magnitude[upper_bin, t]
                )
                # 相位插值，考虑相位环绕
                phase_diff = phase[upper_bin, t] - phase[lower_bin, t]
                # 将相位差归一化到 [-pi, pi]
                phase_diff = ((phase_diff + np.pi) % (2 * np.pi)) - np.pi
                warped_phase[f, t] = phase[lower_bin, t] + alpha * phase_diff
    
    # 重建复数 STFT
    warped_stft = warped_magnitude * torch.exp(1j * warped_phase)
    
    # 使用 ISTFT 重建时域信号
    warped_audio = torch.istft(
        warped_stft,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=torch.hann_window(n_fft, device=device),
        length=audio.shape[0]
    )
    
    return warped_audio


def _interpolate_pitch_ratios(pitch_ratios: torch.Tensor, target_length: int) -> torch.Tensor:
    """
    将 pitch_ratios 插值到目标长度。
    
    参数:
        pitch_ratios: 原始音调比例，形状为 (original_frames,)
        target_length: 目标长度
    
    返回:
        插值后的音调比例，形状为 (target_length,)
    """
    original_length = pitch_ratios.shape[0]
    
    if original_length == target_length:
        return pitch_ratios
    
    # 使用线性插值
    original_indices = torch.linspace(0, original_length - 1, original_length, device=pitch_ratios.device)
    target_indices = torch.linspace(0, original_length - 1, target_length, device=pitch_ratios.device)
    
    # 使用 numpy 的插值函数（更简单）
    original_array = pitch_ratios.cpu().numpy()
    target_array = np.interp(
        target_indices.cpu().numpy(),
        original_indices.cpu().numpy(),
        original_array
    )
    
    return torch.from_numpy(target_array).to(pitch_ratios.device)


# 示例使用
if __name__ == "__main__":
    # 创建示例数据
    sample_rate = 22050
    duration = 2.0  # 秒
    n_samples = int(sample_rate * duration)
    
    # 生成一个简单的猫叫声纹理（正弦波叠加）
    t = torch.linspace(0, duration, n_samples)
    texture = (
        0.5 * torch.sin(2 * np.pi * 200 * t) +  # 基础频率
        0.3 * torch.sin(2 * np.pi * 400 * t) +  # 谐波
        0.2 * torch.sin(2 * np.pi * 600 * t)    # 更高谐波
    )
    
    # 生成音调变化（模拟人声的音调变化）
    n_frames = 100
    pitch_ratio = 1.0 + 0.3 * torch.sin(2 * np.pi * 0.5 * torch.linspace(0, 1, n_frames))
    
    # 应用变换
    warped = _warp_texture_by_pitch(texture, pitch_ratio, sample_rate=sample_rate)
    
    print(f"原始音频形状: {texture.shape}")
    print(f"音调比例形状: {pitch_ratio.shape}")
    print(f"变换后音频形状: {warped.shape}")
    print("变换完成！")
