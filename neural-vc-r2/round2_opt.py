"""实验版权重量化、频谱修整和 Core ML 导出。"""

import shutil
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy import signal
import torch

from benchmark import OpenVoice, resample


def quantized_state(network, path):
    packed = {}
    for key, value in network.state_dict().items():
        weight = value.detach().cpu().contiguous()
        if not weight.is_floating_point() or weight.ndim < 2 or weight.numel() < 256:
            packed[key] = weight
            continue
        rows = weight.reshape(weight.shape[0], -1)
        scales = rows.abs().amax(dim=1).clamp_min(1e-8) / 127
        quantized = (rows / scales[:, None]).round().clamp(-127, 127).to(torch.int8)
        packed[key] = (quantized.reshape(weight.shape), scales)
    torch.save(packed, path)
    restored = {}
    for key, value in torch.load(path, map_location="cpu", weights_only=True).items():
        if isinstance(value, tuple):
            rows, scales = value
            scale_shape = (rows.shape[0],) + (1,) * (rows.ndim - 1)
            value = rows.float() * scales.reshape(scale_shape)
        restored[key] = value
    return restored


class Optimized(OpenVoice):
    def __init__(self, cache, path):
        super().__init__(cache, "cpu")
        self.network.load_state_dict(quantized_state(self.network, path), strict=True)
        self.model_files = [self.model_files[0], path]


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


class ReferenceGraph(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.encoder = network.ref_enc

    def forward(self, spectrogram):
        return self.encoder(spectrogram.transpose(1, 2)).unsqueeze(-1)


class ConverterGraph(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.posterior = network.enc_q
        self.flow = network.flow
        self.decoder = network.dec
        self.zero_g = network.zero_g

    def forward(self, spectrogram, source_embedding, target_embedding, noise):
        # 每帧均有效。把采样随机数做成输入，部署和回归可显式控制。
        mask = torch.ones_like(spectrogram[:, :1, :])
        mix = torch.zeros_like(source_embedding) if self.zero_g else source_embedding
        features = self.posterior.enc(self.posterior.pre(spectrogram), mask, g=mix)
        mean, logs = self.posterior.proj(features).chunk(2, dim=1)
        latent = mean + noise * .3 * torch.exp(logs)
        converted = self.flow(self.flow(latent, mask, g=source_embedding), mask, g=target_embedding, reverse=True)
        decoder_embedding = torch.zeros_like(target_embedding) if self.zero_g else target_embedding
        return self.decoder(converted, g=decoder_embedding)


def exportable_gate(input_a, input_b, _channels):
    # 两半各是原 WN 的 hidden_channels。避免把张量转成切片索引。
    left, right = (input_a + input_b).chunk(2, dim=1)
    return torch.tanh(left) * torch.sigmoid(right)


def coreml_probe(baseline, source, target, out, work, *, bundle=True):
    """在同一台 Mac 上转模型、量化和测固定 10 秒图。"""
    import coremltools as ct

    def package_size(path):
        return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())

    def export(model, values, names, path):
        graph = torch.jit.trace(model.eval(), values, check_trace=False)
        inputs = [ct.TensorType(name=name, shape=value.shape, dtype=np.float32) for name, value in zip(names, values)]
        converted = ct.convert(graph, inputs=inputs, outputs=[ct.TensorType(name="output", dtype=np.float32)],
                               convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17,
                               compute_precision=ct.precision.FLOAT16, skip_model_load=True)
        config = ct.optimize.coreml.OptimizationConfig(
            global_config=ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", weight_threshold=512))
        packed = ct.optimize.coreml.linear_quantize_weights(converted, config)
        packed.save(str(path))
        return ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_GPU)

    tree = work / "coreml"
    tree.mkdir(exist_ok=True)
    reference_path = tree / "Reference.mlpackage"
    converter_path = tree / "Converter.mlpackage"
    with torch.no_grad():
        source_spec = baseline.spec(source.heldout.audio, source.heldout.rate)
        target_audio = resample(target.ref.audio, target.ref.rate, baseline.rate)
        size = 10 * baseline.rate
        target_audio = np.pad(target_audio[:size], (0, max(0, size - len(target_audio))))
        target_spec = baseline.spec(target_audio, baseline.rate)
        speaker = ReferenceGraph(baseline.network).eval()
        source_embedding, target_embedding = speaker(source_spec), speaker(target_spec)
        noise = torch.randn(1, baseline.network.enc_q.out_channels, source_spec.shape[-1])
        names = ("spectrogram", "source_embedding", "target_embedding", "noise")
        model = ConverterGraph(baseline.network).eval()
        values = (source_spec, source_embedding, target_embedding, noise)
        direct = model(*values).cpu().numpy()[0, 0]
        ref = export(speaker, (target_spec,), ("spectrogram",), reference_path)
        with patch("openvoice.commons.fused_add_tanh_sigmoid_multiply", exportable_gate):
            changed = model(*values).cpu().numpy()[0, 0]
            np.testing.assert_allclose(changed, direct, rtol=1e-5, atol=1e-6)
            converter = export(model, values, names, converter_path)

    src = ref.predict({"spectrogram": source_spec.numpy()})["output"]
    dst = ref.predict({"spectrogram": target_spec.numpy()})["output"]
    values = dict(zip(names, (source_spec.numpy(), src, dst, noise.numpy())))
    output = converter.predict(values)["output"][0, 0]
    times = []
    for _ in range(3):
        start = perf_counter()
        converter.predict(values)
        times.append(perf_counter() - start)
    if bundle:
        shutil.make_archive(str(out / "prototype-coreml-int8"), "zip", tree)
    return {"compute_units": "CPU_AND_GPU", "minimum_ios": 17, "input_seconds": 10,
            "reference_package_bytes": package_size(reference_path), "converter_package_bytes": package_size(converter_path),
            "warm_converter_seconds": times,
            "waveform_cosine_against_pytorch_same_noise": float(np.dot(direct, output) /
                                                               (np.linalg.norm(direct) * np.linalg.norm(output)))}
