"""Measure the round-two Core ML path using the same source clip as the App."""

import numpy as np
import torch
import torch.nn.functional as F


class PythonReference:
    def __init__(self, compiled, rate, sources, targets, resample, spectral_repair):
        import coremltools as ct

        units = ct.ComputeUnit.CPU_AND_GPU
        encoder = ct.models.CompiledMLModel(str(compiled / "Reference.mlmodelc"), compute_units=units)
        self.converter = ct.models.CompiledMLModel(str(compiled / "Converter.mlmodelc"), compute_units=units)
        self.rate = rate
        self.spectral_repair = spectral_repair
        self.sources = {item.id: self.spectrogram(resample(item.heldout.audio, item.heldout.rate, rate))
                        for item in sources}
        self.source_profiles = {key: encoder.predict({"spectrogram": spec})["output"]
                                for key, spec in self.sources.items()}
        self.target_profiles = {item.id: encoder.predict({"spectrogram": self.spectrogram(
            resample(item.ref.audio, item.ref.rate, rate))})["output"] for item in targets}
        torch.manual_seed(5183)
        self.noise = torch.randn(1, 192, next(iter(self.sources.values())).shape[-1]).numpy()

    def spectrogram(self, audio):
        size = 10 * self.rate
        fixed = np.pad(audio[:size], (0, max(0, size - len(audio))))
        waveform = F.pad(torch.from_numpy(fixed)[None, None, :], (384, 384), mode="reflect").squeeze(1)
        spectrum = torch.stft(waveform, n_fft=1024, hop_length=256, win_length=1024,
                              window=torch.hann_window(1024), center=False, return_complex=True)
        return (spectrum.real.square() + spectrum.imag.square() + 1e-6).sqrt().numpy()

    def convert(self, source, target):
        inputs = {"spectrogram": self.sources[source.id], "source_embedding": self.source_profiles[source.id],
                  "target_embedding": self.target_profiles[target.id], "noise": self.noise}
        audio = self.converter.predict(inputs)["output"][0, 0]
        return self.spectral_repair(audio, self.rate, target.ref, source.heldout)
