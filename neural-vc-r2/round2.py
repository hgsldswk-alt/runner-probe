"""在同批约十秒真人语音上对比三个开源模型、自研试验版和 Swift DSP v6。"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
from time import perf_counter
import traceback

from faster_whisper import WhisperModel
import numpy as np
import parselmouth
from resemblyzer import VoiceEncoder
from scipy import signal
import soundfile as sf
import torch

from benchmark import (Clip, FACodec, OpenVoice, cosine, embed, resample, source_tree,
                       validate_audio)
from round2_opt import Optimized, align_loudness, coreml_probe, loudness, spectral_repair
from round2_samples import select_fixtures


RATE = 22050
GAP_FRAMES = 13230
KNN_REV = "c616845c4e309e24d5927f15adbdf277a3d65358"
ORDER = ("openvoice", "knn", "facodec", "optimized")
SEED = 5183


class KNN:
    def __init__(self, cache):
        root = source_tree(cache, "bshall", "knn-vc", KNN_REV)
        self.hub = cache / "knn-hub"
        torch.hub.set_dir(str(self.hub))
        self.network = torch.hub.load(str(root), "knn_vc", source="local", pretrained=True, device="cpu")
        self.rate = self.network.sr
        self.device = "cpu"
        self.model_files = sorted((self.hub / "checkpoints").glob("*.pt")) + [root / "hifigan/config_v1_wavlm.json"]
        self.parameters = sum(p.numel() for p in self.network.parameters())
        self.encoder_parameters = sum(p.numel() for p in self.network.wavlm.parameters())

    def wav_tensor(self, clip):
        return torch.from_numpy(resample(clip.audio, clip.rate, self.rate))

    def prepare(self, item):
        if item.role == "target":
            return self.network.get_matching_set([self.wav_tensor(item.ref)])
        return None

    def convert(self, source, _source_ref, target_ref):
        features = self.network.get_features(self.wav_tensor(source))
        matched = self.network.match(features, target_ref, device=self.device)
        return matched.reshape(-1).cpu().numpy(), self.rate

    def to(self, device):
        if device == "mps":
            self.network.weighting = self.network.weighting.to(device=device, dtype=torch.float32)
        else:
            self.network.weighting = self.network.weighting.to(device)
        self.network.to(device)
        self.network.device = torch.device(device)
        self.device = device


class FAC(FACodec):
    def to(self, device):
        self.encoder.to(device)
        self.decoder.to(device)
        self.device = device

    def encode(self, clip):
        wav = torch.from_numpy(resample(clip.audio, clip.rate, self.rate))[None, None, :].to(self.device)
        features = self.encoder(wav)
        prosody = self.encoder.get_prosody_feature(wav)
        _, codes, _, _, timbre = self.decoder(features, prosody, eval_vq=False, vq=True)
        return codes, timbre

    @torch.inference_mode()
    def convert(self, source, _source_ref, target_ref):
        codes, _ = self.encode(source)
        latents = self.decoder.vq2emb(codes, use_residual=False)
        return self.decoder.inference(latents, target_ref)[0, 0].float().cpu().numpy(), self.rate


def to_device(model, device):
    if isinstance(model, OpenVoice):
        model.network.to(device)
        model.device = device
    else:
        model.to(device)


def seed_conversion(device):
    torch.manual_seed(SEED)
    if device == "mps":
        torch.mps.manual_seed(SEED)
        torch.mps.synchronize()


def edit_distance(first, second):
    row = list(range(len(second) + 1))
    for i, token in enumerate(first, 1):
        current = [i]
        for j, other in enumerate(second, 1):
            current.append(min(current[-1] + 1, row[j] + 1, row[j - 1] + (token != other)))
        row = current
    return row[-1]


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower().replace("’", "'"))


def frequency_detail(audio, rate):
    hz, spectrum = signal.welch(audio, rate, nperseg=min(1024, audio.size))
    high = float(100 * spectrum[(hz >= 4000) & (hz <= 7800)].sum() /
                 max(1e-12, spectrum[(hz >= 80) & (hz <= 7800)].sum()))
    harmonicity = parselmouth.Sound(audio, sampling_frequency=rate).to_harmonicity_ac(
        time_step=.01, minimum_pitch=65, silence_threshold=.1, periods_per_window=4.5)
    voiced = harmonicity.values[0][harmonicity.values[0] > -199]
    return high, float(np.median(voiced)) if voiced.size else None, int(voiced.size)


def audio_metrics(audio, rate, fixture, target_emb, source_emb, encoder, asr, source_lufs):
    validate_audio(audio)
    sample = resample(audio, rate, RATE)
    hf, hnr, frames = frequency_detail(sample, RATE)
    features = embed(encoder, sample, RATE)
    segments, _ = asr.transcribe(resample(audio, rate, 16000), language="en", beam_size=5,
                                 condition_on_previous_text=False, vad_filter=False)
    hypothesis = " ".join(seg.text.strip() for seg in segments).strip()
    expected, actual = words(fixture.transcript), words(hypothesis)
    wer_errors = edit_distance(expected, actual)
    char_expected, char_actual = "".join(expected), "".join(actual)
    cer_errors = edit_distance(char_expected, char_actual)
    measured_lufs = loudness(sample, RATE)
    clipping = np.abs(audio) >= 1
    return {"target_cosine": cosine(features, target_emb), "source_cosine": cosine(features, source_emb),
            "wer": wer_errors / len(expected), "wer_errors": wer_errors, "truth_words": len(expected),
            "cer": cer_errors / len(char_expected), "cer_errors": cer_errors, "truth_characters": len(char_expected),
            "transcript": hypothesis, "hf_energy_pct": hf, "hnr_db": hnr, "hnr_frames": frames,
            "loudness_lufs": measured_lufs, "loudness_diff_db": measured_lufs - source_lufs,
            "clip_samples": int(clipping.sum()), "clip_events": int(np.sum(clipping & ~np.r_[False, clipping[:-1]])),
            "peak_dbfs": float(20 * np.log10(np.max(np.abs(audio)))), "output_seconds": len(audio) / rate}


def wav_bytes(audio, rate):
    target = io.BytesIO()
    sf.write(target, audio, rate, subtype="PCM_16", format="WAV")
    return target.getvalue()


def dsp_pair(dsp, source, target, work):
    source_path, target_path, result_path = (work / f"{name}.wav" for name in ("dsp_in", "dsp_ref", "dsp_out"))
    for clip, path in ((source.heldout, source_path), (target.ref, target_path)):
        sf.write(path, resample(clip.audio, clip.rate, RATE), RATE, subtype="FLOAT")
    result = subprocess.run([dsp, str(source_path), str(target_path), str(result_path)], check=True,
                            capture_output=True, text=True, timeout=60)
    seconds, lowpass = map(float, result.stdout.splitlines()[-1].split())
    audio, rate = sf.read(result_path, dtype="float32")
    return audio, rate, seconds, lowpass


def describe_model(model):
    files = [{"name": path.name, "bytes": path.stat().st_size,
              "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest()}
             for path in model.model_files]
    return {"parameters": model.parameters, "bytes": sum(item["bytes"] for item in files),
            "files": files, "encoder_parameters": getattr(model, "encoder_parameters", None)}


def pairs_for(model, key, device, sources, targets, sound, ledger, strict=False):
    to_device(model, device)
    samples = sources + targets
    enrollments = {}
    references = {}
    for item in samples:
        if device == "mps":
            torch.mps.synchronize()
        start = perf_counter()
        references[item.id] = model.prepare(item)
        if device == "mps":
            torch.mps.synchronize()
        enrollments[item.id] = perf_counter() - start

    # 先预热，再记录相同两段、六目标的转换耗时。计时不含模型载入及参考登记。
    seed_conversion(device)
    model.convert(sources[0].heldout, references[sources[0].id], references[targets[0].id])
    for source in sources:
        for target in targets:
            seed_conversion(device)
            start = perf_counter()
            a, rate = model.convert(source.heldout, references[source.id], references[target.id])
            if key == "optimized":
                a = spectral_repair(a, rate, target.ref, source.heldout)
            if device == "mps":
                torch.mps.synchronize()
            seconds = perf_counter() - start
            validate_audio(a)
            label = f"{source.id}_to_{target.id}"
            ledger[label]["times"].setdefault(key, {})[device] = seconds
            if not strict:
                sound[label][key] = (a, rate)
            print(f"{device} {key} {label} {seconds:.3f}s", flush=True)
    return enrollments


def output_pairs(out, sound, ledger, sources, targets, encoder, asr):
    csv_rows = []
    embeddings = {item.id: embed(encoder, item.heldout.audio, item.heldout.rate) for item in sources + targets}
    silence = np.zeros(GAP_FRAMES, np.float32)
    for source in sources:
        source_lufs = loudness(resample(source.heldout.audio, source.heldout.rate, RATE), RATE)
        for target in targets:
            label = f"{source.id}_to_{target.id}"
            row = ledger[label]
            files = sound[label]
            samples = {"target_reference": (target.ref.audio, target.ref.rate),
                       "target_heldout": (target.heldout.audio, target.heldout.rate),
                       "source": (source.heldout.audio, source.heldout.rate), **files}
            row["target_reference_cosine"] = cosine(embed(encoder, target.ref.audio, target.ref.rate), embeddings[target.id])
            for key in ("source", *ORDER, "dsp"):
                if key not in samples:
                    continue
                audio, rate = samples[key]
                numbers = audio_metrics(audio, rate, source, embeddings[target.id], embeddings[source.id],
                                        encoder, asr, source_lufs)
                row["metrics"][key] = numbers
                times = row["times"].get(key, {})
                csv_rows.append({"source": source.id, "target": target.id, "category": target.category, "method": key,
                                 "seconds_cpu": times.get("cpu"), "seconds_mps": times.get("mps"), **numbers})

            # 原始量化评估用未响度归一的转换波形。合辑统一 -24 LUFS 并留峰值余量。
            order = [key for key in ("target_reference", "source", *ORDER, "dsp") if key in samples]
            pieces = []
            row["listen_segments"] = []
            for key in order:
                a, rate = samples[key]
                matched = align_loudness(resample(a, rate, RATE), RATE, -24)
                row["listen_segments"].append({"method": key, "frames": len(matched)})
                pieces.extend((matched, silence))
            (out / f"listen_{label}.wav").write_bytes(wav_bytes(np.concatenate(pieces[:-1]), RATE))
            print(f"scored {label}: {', '.join(order)}", flush=True)
    if csv_rows:
        with (out / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)


def measure_coreml_batch(baseline, sources, targets, ledger, out, cache):
    import coremltools as ct

    metadata = coreml_probe(baseline, sources[0], targets[0], out, cache, bundle=False)
    tree = cache / "coreml"
    options = {"compute_units": ct.ComputeUnit.CPU_AND_GPU}
    ref = ct.models.MLModel(str(tree / "Reference.mlpackage"), **options)
    converter = ct.models.MLModel(str(tree / "Converter.mlpackage"), **options)
    encoder = VoiceEncoder(device="cpu")
    asr = WhisperModel("tiny", device="cpu", compute_type="int8", cpu_threads=3, download_root=str(cache / "whisper"))
    items = sources + targets
    embeddings = {item.id: embed(encoder, item.heldout.audio, item.heldout.rate) for item in items}
    profiles = {}
    length = 10 * baseline.rate
    for item in items:
        samples = resample(item.ref.audio, item.ref.rate, baseline.rate)
        fixed = np.pad(samples[:length], (0, max(0, length - len(samples))))
        spec = baseline.spec(fixed, baseline.rate).numpy()
        profiles[item.id] = ref.predict({"spectrogram": spec})["output"]
    for source in sources:
        for target in targets:
            torch.manual_seed(SEED)
            start = perf_counter()
            source_spec = baseline.spec(source.heldout.audio, source.heldout.rate)
            noise = torch.randn(1, baseline.network.enc_q.out_channels, source_spec.shape[-1])
            value = converter.predict({"spectrogram": source_spec.numpy(), "noise": noise.numpy(),
                                       "source_embedding": profiles[source.id],
                                       "target_embedding": profiles[target.id]})["output"][0, 0]
            audio = spectral_repair(value, baseline.rate, target.ref, source.heldout)
            seconds = perf_counter() - start
            label = f"{source.id}_to_{target.id}"
            source_lufs = loudness(resample(source.heldout.audio, source.heldout.rate, RATE), RATE)
            ledger[label]["metrics"]["coreml_int8"] = audio_metrics(
                audio, baseline.rate, source, embeddings[target.id], embeddings[source.id], encoder, asr, source_lufs)
            ledger[label]["times"]["coreml_int8"] = {"cpu_and_gpu": seconds}
            (out / f"coreml_{label}.wav").write_bytes(wav_bytes(audio, baseline.rate))
            print(f"Core ML {label} {seconds:.3f}s", flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dsp")
    parser.add_argument("--skip-coreml", action="store_true")
    parser.add_argument("--deployment-only", action="store_true")
    parser.add_argument("--coreml-quality-only", action="store_true")
    args = parser.parse_args()
    out, cache = args.out, args.cache
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    fixtures = select_fixtures(cache)
    sources = [item for item in fixtures if item.role == "source"]
    targets = [item for item in fixtures if item.role == "target"]
    assert len(sources) == 2 and len(targets) == 6
    ledger = {f"{s.id}_to_{t.id}": {"source": s.id, "target": t.id, "category": t.category,
                                  "metrics": {}, "times": {}}
              for s in sources for t in targets}
    sounds = {key: {} for key in ledger}
    mps = torch.backends.mps.is_available()
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    elif Path("/proc/cpuinfo").is_file():
        cpu = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    status = {"environment": {"os": platform.platform(), "architecture": platform.machine(), "cpu": cpu,
                              "torch": torch.__version__, "torch_threads": 3,
                              "mps_built": torch.backends.mps.is_built(), "mps_available": mps,
                              "mps_cpu_fallback": False, "whisper": "Systran/faster-whisper-tiny, CPU int8, en beam=5"},
              "sample_rate": RATE, "gap_frames": GAP_FRAMES, "fixtures": [item.metadata() for item in fixtures],
              "models": {}, "pairs": ledger, "errors": {}}
    manifest = out / "results.json"

    def snapshot():
        manifest.write_text(json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def failure(key, e):
        status["errors"][key] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        snapshot()

    snapshot()
    if args.coreml_quality_only:
        try:
            status["coreml"] = measure_coreml_batch(
                OpenVoice(cache, "cpu"), sources, targets, ledger, out, cache)
        except Exception as e:
            failure("coreml_quality", e)
            raise
        snapshot()
        return
    if args.deployment_only:
        try:
            status["coreml"] = coreml_probe(OpenVoice(cache, "cpu"), sources[0], targets[0], out, cache)
        except Exception as e:
            failure("coreml", e)
        snapshot()
        if mps:
            try:
                model = KNN(cache)
                status["models"]["knn"] = describe_model(model)
                times = pairs_for(model, "knn", "mps", sources, targets, sounds, ledger, strict=True)
                status["models"]["knn"]["enrollment_seconds"] = {"mps": times}
            except Exception as e:
                failure("knn_mps", e)
        snapshot()
        if status["errors"] or not mps:
            raise SystemExit("端侧补测含未完成项，已保存逐项诊断。")
        return
    for key, constructor in (
        ("openvoice", lambda: OpenVoice(cache, "cpu")),
        ("knn", lambda: KNN(cache)),
        ("facodec", lambda: FAC(cache)),
        ("optimized", lambda: Optimized(cache, out / "prototype-int8.pt")),
    ):
        try:
            model = constructor()
            meta = status["models"][key] = describe_model(model)
            meta["enrollment_seconds"] = {"cpu": pairs_for(model, key, "cpu", sources, targets, sounds, ledger)}
            if mps:
                try:
                    meta["enrollment_seconds"]["mps"] = pairs_for(model, key, "mps", sources, targets, sounds, ledger, strict=True)
                except Exception as e:
                    failure(f"{key}_mps", e)
            del model
        except Exception as e:
            failure(key, e)
        snapshot()

    for source in sources:
        for target in targets:
            if not args.dsp:
                continue
            label = f"{source.id}_to_{target.id}"
            try:
                a, rate, seconds, lowpass = dsp_pair(args.dsp, source, target, cache)
                validate_audio(a)
                sounds[label]["dsp"] = (a, rate)
                ledger[label]["times"]["dsp"] = {"cpu": seconds}
                ledger[label]["dsp_lowpass_hz"] = lowpass
            except Exception as e:
                failure(f"dsp_{label}", e)
    scorer = VoiceEncoder(device="cpu")
    recognizer = WhisperModel("tiny", device="cpu", compute_type="int8", cpu_threads=3, download_root=str(cache / "whisper"))
    output_pairs(out, sounds, ledger, sources, targets, scorer, recognizer)
    snapshot()
    if not args.skip_coreml:
        try:
            status["coreml"] = coreml_probe(OpenVoice(cache, "cpu"), sources[0], targets[0], out, cache)
        except Exception as e:
            failure("coreml", e)
        snapshot()
    expected = {"source", *ORDER}
    if args.dsp:
        expected.add("dsp")
    if any(set(row["metrics"]) != expected for row in ledger.values()):
        raise SystemExit("至少一个 CPU 对比缺结果，请检查 results.json 中的具体错误。")


if __name__ == "__main__":
    main()
