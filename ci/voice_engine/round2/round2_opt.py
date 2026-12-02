import numpy as np
from scipy import signal

from benchmark import resample


def loudness(audio, rate):
    import pyloudnorm as pyln

    return float(pyln.Meter(rate).integrated_loudness(audio))


def align_loudness(audio, rate, reference_lufs):
    gain = 10 ** ((reference_lufs - loudness(audio, rate)) / 20)
    peak = max(1e-8, float(np.max(np.abs(audio))))
    return (audio * min(gain, .98 / peak)).astype(np.float32)


def spectral_repair(audio, rate, reference, source):
    """只修参考支持的频段。窄峰修整和高频补偿均有增益上限。"""
    clean = resample(reference.audio, reference.rate, rate)
    freqs, actual = signal.welch(audio, rate, nperseg=1024)
    _, target = signal.welch(clean, rate, nperseg=1024)
    band = (freqs >= 700) & (freqs <= 3500)
    actual /= max(1e-12, actual[band].sum())
    target /= max(1e-12, target[band].sum())
    tonal = 10 * np.log10(np.maximum(actual, 1e-12))
    smooth = signal.medfilt(tonal, kernel_size=11)
    excess = 10 * np.log10(np.maximum(actual, 1e-12) / np.maximum(target, 1e-12))
    peaks, _ = signal.find_peaks(tonal - smooth, height=8, distance=12)
    grid = np.linspace(0, rate / 2, 257)
    gain = np.zeros_like(grid)
    for index in sorted(peaks, key=lambda i: excess[i], reverse=True)[:8]:
        freq = freqs[index]
        if 1800 < freq < 6500 and excess[index] > 7:
            gain -= min(1.5, (excess[index] - 7) / 6) * np.exp(-.5 * ((grid - freq) / 120) ** 2)
    high = (freqs >= 3600) & (freqs <= 6900)
    high_gap = 10 * np.log10(max(1e-12, target[high].sum()) / max(1e-12, actual[high].sum()))
    gain += np.clip(high_gap * .25, 0, 1.8) * np.clip((grid - 3500) / 1500, 0, 1)
    taps = signal.firwin2(129, grid, 10 ** (np.clip(gain, -2.5, 1.8) / 20), fs=rate)
    repaired = signal.fftconvolve(audio, taps, mode="same").astype(np.float32)
    return align_loudness(repaired, rate, loudness(source.audio, source.rate))
