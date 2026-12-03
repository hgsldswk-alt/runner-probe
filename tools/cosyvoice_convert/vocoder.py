"""Real-valued synthesis kernels for the HiFT export."""

import torch
from torch import nn
from torch.nn import functional as F


class RealSpectrum(nn.Module):
    def __init__(self, fft_size, hop, window):
        super().__init__()
        self.hop = hop
        self.half_window = fft_size // 2
        indices = torch.arange(fft_size, dtype=torch.float64)
        phase = 2 * torch.pi / fft_size * indices[:self.half_window + 1, None] * indices[None]
        basis = torch.cat((phase.cos(), -phase.sin()))
        multiplicity = torch.full((self.half_window + 1,), 2.)
        multiplicity[0] = multiplicity[-1] = 1.
        self.register_buffer('analysis', (basis * window).float().unsqueeze(1))
        synthesis = basis * multiplicity.repeat(2)[:, None] / fft_size
        self.register_buffer('synthesis', (synthesis * window).float().unsqueeze(1))
        self.register_buffer('energy', window.square().reshape(1, 1, -1))

    def stft(self, audio):
        padded = F.pad(audio.unsqueeze(1), (self.half_window, self.half_window), mode='reflect')
        parts = F.conv1d(padded, self.analysis, stride=self.hop)
        return parts.split(self.half_window + 1, dim=1)

    def istft(self, magnitude, phase):
        magnitude = magnitude.clamp(max=100)
        coordinates = torch.cat((magnitude * phase.cos(), magnitude * phase.sin()), dim=1)
        audio = F.conv_transpose1d(coordinates, self.synthesis, stride=self.hop)
        envelope = F.conv_transpose1d(torch.ones_like(magnitude[:, :1]), self.energy, stride=self.hop)
        return (audio / envelope.clamp_min(1e-12))[:, 0, self.half_window:-self.half_window]


class Vocoder(nn.Module):
    def __init__(self, hift):
        super().__init__()
        self.hift = hift
        self.spectrum = RealSpectrum(hift.istft_params['n_fft'], hift.istft_params['hop_len'], hift.stft_window)
        self.hift._stft = self.spectrum.stft
        self.hift._istft = self.spectrum.istft
        source = hift.m_source.l_sin_gen
        if not source.causal or source.flag_for_pulse:
            raise ValueError('Unexpected generator variant')
        self.scale = int(source.upsample_scale)
        self.rate = source.sampling_rate
        self.threshold = source.voiced_threshold
        self.amplitude = source.sine_amp
        self.noise_scale = source.noise_std
        if self.scale % 2 or self.scale < 4 or hift.f0_upsamp.mode != 'nearest':
            raise ValueError('Expected even nearest-neighbor harmonic expansion')
        self.register_buffer('harmonics', torch.arange(1, source.harmonic_num + 2, dtype=torch.float32))

    def forward(self, mel, noise):
        f0 = self.hift.f0_predictor(mel, finalize=True)
        # Upstream upsamples by nearest then linearly samples the middle of each
        # repeated frame. The initial phase offset at sample zero is never sampled.
        rad = torch.remainder(f0.unsqueeze(-1) * self.harmonics / self.rate, 1)
        phase = torch.cumsum(rad, dim=1) * (2 * torch.pi * self.scale)
        sinusoids = phase.sin().repeat_interleave(self.scale, dim=1)
        voiced = (f0 > self.threshold).to(f0.dtype)
        voiced = voiced.repeat_interleave(self.scale, dim=1).unsqueeze(2)
        amplitude = voiced * self.noise_scale + (1 - voiced) * self.amplitude / 3
        excitation = sinusoids * self.amplitude * voiced + noise * amplitude
        merged = self.hift.m_source.l_linear(excitation).tanh().transpose(1, 2)
        return self.hift.decode(mel, merged, finalize=True)


def fold_weight_norm(model):
    for layer in model.modules():
        if torch.nn.utils.parametrize.is_parametrized(layer, 'weight'):
            torch.nn.utils.parametrize.remove_parametrizations(layer, 'weight')
        elif hasattr(layer, 'weight_g') and hasattr(layer, 'weight_v'):
            torch.nn.utils.remove_weight_norm(layer)
