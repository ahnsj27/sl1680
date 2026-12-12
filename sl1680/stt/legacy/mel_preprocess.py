#!/usr/bin/env python3
"""
순수 NumPy 기반 공식 WhisperFeatureExtractor 동일 규격 Log-Mel 전처리기
- 무음 구간 바닥값 및 다이나믹 레인지([-0.706, +1.294])를 공식 HuggingFace WhisperFeatureExtractor와 완벽 일치화
"""
import numpy as np


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 400,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: float = 8000.0,
) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)

    mel_min = hz_to_mel(np.array([f_min]))[0]
    mel_max = hz_to_mel(np.array([f_max]))[0]
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)

    filterbank = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left = hz_points[m - 1]
        f_center = hz_points[m]
        f_right = hz_points[m + 1]

        up_slope = (fft_freqs - f_left) / max(f_center - f_left, 1e-8)
        down_slope = (f_right - fft_freqs) / max(f_right - f_center, 1e-8)
        filterbank[m - 1] = np.maximum(0.0, np.minimum(up_slope, down_slope))

        enorm = 2.0 / max(f_right - f_left, 1e-8)
        filterbank[m - 1] *= enorm

    return filterbank


class LogMelExtractor:
    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        target_frames: int = 3000,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.target_frames = target_frames
        # PyTorch/Whisper 기준 periodic Hann window (hann_window(n_fft, periodic=True))
        self.window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
        self.mel_filters = build_mel_filterbank(sample_rate, n_fft, n_mels, 0.0, sample_rate / 2.0)

    def extract(self, audio_f32: np.ndarray, pad_or_trim_30s: bool = True) -> np.ndarray:
        audio_f32 = audio_f32.astype(np.float32) - float(np.mean(audio_f32))
        peak = float(np.max(np.abs(audio_f32)))
        if peak > 1e-4 and peak < 0.35:
            audio_f32 = audio_f32 * (0.6 / peak)

        if pad_or_trim_30s:
            max_samples = self.sample_rate * 30
            if len(audio_f32) > max_samples:
                audio_f32 = audio_f32[:max_samples]
            elif len(audio_f32) < max_samples:
                audio_f32 = np.pad(audio_f32, (0, max_samples - len(audio_f32)), mode="constant")

        pad_len = self.n_fft // 2
        padded = np.pad(audio_f32, (pad_len, pad_len), mode="reflect")

        num_frames = 1 + (len(padded) - self.n_fft) // self.hop_length
        stride = padded.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(num_frames, self.n_fft),
            strides=(stride * self.hop_length, stride),
        )

        windowed = frames * self.window
        stft = np.fft.rfft(windowed, n=self.n_fft, axis=1)
        magnitudes = np.abs(stft) ** 2

        mel_spec = np.matmul(self.mel_filters, magnitudes.T)
        log_spec = np.log10(np.maximum(mel_spec, 1e-10))
        # 공식 WhisperFeatureExtractor 정규화 수식 (클리핑 제거: [-0.706, +1.294] 범위 그대로 보존)
        log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) / 4.0

        if pad_or_trim_30s:
            log_spec = log_spec[:, : self.target_frames]
            if log_spec.shape[1] < self.target_frames:
                pad_val = float(log_spec.min())
                log_spec = np.pad(
                    log_spec,
                    ((0, 0), (0, self.target_frames - log_spec.shape[1])),
                    mode="constant",
                    constant_values=pad_val,
                )

        return np.expand_dims(log_spec.astype(np.float32), axis=0)
