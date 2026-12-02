"""在 CPU 或 MPS 上比较真人录音的音色转换。"""

import argparse
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import tarfile
from time import perf_counter, sleep
import traceback
import urllib.request

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call as praat
import soundfile as sf
import torch
from resemblyzer import VoiceEncoder, preprocess_wav


SAMPLE_RATE = 22050
GAP_SECONDS = 0.6
DATASET = "https://www.openslr.org/resources/12/test-clean.tar.gz"
OPENVOICE_REV = "74a1d147b17a8c3092dd5430504bd83ef6c7eb23"
OPENVOICE_WEIGHTS_REV = "f36e7edfe1684461a8343844af60babc2efbb727"
AMPHION_REV = "26f6883110181f1dbfe95c70a7c7dbaf4de5f42a"
FACODEC_WEIGHTS_REV = "314afc3ea1455ba881a0e484ef9408b6cb996736"


def fetch(url, path, digest=None, algorithm="sha256"):
    def valid(candidate):
        if not candidate.is_file() or not candidate.stat().st_size:
            return False
        if digest is None:
            return True
        with candidate.open("rb") as stream:
            return hashlib.file_digest(stream, algorithm).hexdigest() == digest

    if valid(path):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    for attempt in range(3):
        try:
            print(f"下载 {path.name}（第 {attempt + 1} 次）", flush=True)
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
            if not valid(temporary):
                raise OSError(f"{path.name} 文件校验失败")
            temporary.replace(path)
            return path
        except OSError:
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def source_tree(cache, owner, repo, revision):
    root = cache / f"{repo}-{revision}"
    if not (root / "LICENSE").is_file():
        archive = fetch(f"https://codeload.github.com/{owner}/{repo}/tar.gz/{revision}",
                        cache / f"{repo}-{revision}.tar.gz")
        temporary = cache / f".{root.name}.unpacking"
        temporary.mkdir(exist_ok=True)
        with tarfile.open(archive) as package:
            package.extractall(temporary, filter="data")
        (temporary / root.name).rename(root)
        temporary.rmdir()
    return root


@dataclass(frozen=True)
class Clip:
    id: str
    chapter: str
    audio: np.ndarray
    rate: int


@dataclass(frozen=True)
class Speaker:
    id: str
    sex: str
    role: str
    reader: str
    ref: Clip
    heldout: Clip


def select_samples(cache):
    archive = fetch(DATASET, cache / "test-clean.tar.gz", "32fa31d27d2e1cad72775fee3f4849a9", "md5")
    candidates = {}
    metadata = {}
    with tarfile.open(archive, "r|gz") as bundle:
        for member in bundle:
            if not member.isfile():
                continue
            path = PurePosixPath(member.name)
            if path.name == "SPEAKERS.TXT":
                for line in bundle.extractfile(member).read().decode("utf-8-sig").splitlines():
                    if line.strip().startswith(";") or not line.strip():
                        continue
                    speaker, sex, subset, _, reader = (value.strip() for value in line.split("|", 4))
                    if subset == "test-clean":
                        metadata[speaker] = (sex, reader)
                continue
            if len(path.parts) != 5 or path.parts[:2] != ("LibriSpeech", "test-clean") or path.suffix != ".flac":
                continue
            speaker, chapter = path.parts[2:4]
            clips = candidates.setdefault(speaker, [])
            if len(clips) >= 2 and clips[0].chapter != clips[1].chapter:
                continue
            if len(clips) >= 2 and clips[0].chapter == chapter:
                continue
            data = io.BytesIO(bundle.extractfile(member).read())
            info = sf.info(data)
            if info.channels != 1 or not 5 <= info.duration <= 10:
                continue
            data.seek(0)
            audio, rate = sf.read(data, dtype="float32")
            if len(clips) == 2:
                clips.pop()
            clips.append(Clip(path.stem, chapter, audio, rate))

    selected = []
    for sex in ("M", "F"):
        ids = sorted((speaker for speaker, (label, _) in metadata.items()
                      if label == sex and len(candidates.get(speaker, [])) == 2), key=int)[:3]
        if len(ids) != 3:
            raise RuntimeError(f"test-clean 中符合片段时长的 {sex} 说话人不足 3 位")
        for index, speaker in enumerate(ids):
            selected.append(Speaker(speaker, sex, "source" if index == 0 else "target",
                                    metadata[speaker][1], *candidates[speaker]))
    return selected


def resample(audio, rate, target_rate):
    if rate == target_rate:
        return audio
    return librosa.resample(audio, orig_sr=rate, target_sr=target_rate)


def validate_audio(audio):
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-4:
        raise RuntimeError("生成了空白或非有限值音频")


class OpenVoice:
    name = "OpenVoice v2 Tone Color Converter"
    license = "MIT"

    def __init__(self, cache, device):
        source = source_tree(cache, "myshell-ai", "OpenVoice", OPENVOICE_REV)
        sys.path.insert(0, str(source))
        from openvoice.mel_processing import spectrogram_torch
        from openvoice.models import SynthesizerTrn

        root = cache / "openvoice-v2"
        base = f"https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/{OPENVOICE_WEIGHTS_REV}/converter"
        config = fetch(f"{base}/config.json", root / "config.json")
        weights = fetch(f"{base}/checkpoint.pth", root / "checkpoint.pth",
                        "9652c27e92b6b2a91632590ac9962ef7ae2b712e5c5b7f4c34ec55ee2b37ab9e")
        settings = json.loads(config.read_text(encoding="utf-8"))
        self.data = settings["data"]
        self.rate = self.data["sampling_rate"]
        self.device = device
        self.spectrogram = spectrogram_torch
        network = SynthesizerTrn(0, self.data["filter_length"] // 2 + 1,
                                 n_speakers=self.data["n_speakers"], **settings["model"])
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        network.load_state_dict(checkpoint["model"], strict=True)
        self.network = network.eval().to(device)
        self.model_files = [config, weights]
        self.parameters = sum(parameter.numel() for parameter in network.parameters())

    def spec(self, audio, sample_rate):
        y = torch.from_numpy(resample(audio, sample_rate, self.rate)).to(self.device).unsqueeze(0)
        return self.spectrogram(y, self.data["filter_length"], self.rate, self.data["hop_length"],
                                self.data["win_length"], center=False)

    @torch.inference_mode()
    def prepare(self, speaker):
        spec = self.spec(speaker.ref.audio, speaker.ref.rate)
        return self.network.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)

    @torch.inference_mode()
    def convert(self, source, source_ref, target_ref):
        spec = self.spec(source.audio, source.rate)
        lengths = torch.tensor([spec.shape[-1]], device=self.device)
        wav = self.network.voice_conversion(spec, lengths, sid_src=source_ref, sid_tgt=target_ref, tau=0.3)[0]
        return wav[0, 0].float().cpu().numpy(), self.rate


class FACodec:
    name = "Amphion FACodec V2"
    license = "Apache-2.0"
    device = "cpu"
    rate = 16000

    def __init__(self, cache):
        source = source_tree(cache, "open-mmlab", "Amphion", AMPHION_REV)
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                        "einops==0.8.1", "pyworld==0.3.5"], check=True)
        sys.path.insert(0, str(source))
        from models.codec.ns3_codec import FACodecDecoderV2, FACodecEncoderV2

        base = f"https://huggingface.co/Amphion/naturalspeech3_facodec/resolve/{FACODEC_WEIGHTS_REV}"
        files = {
            "ns3_facodec_encoder_v2.bin": "26636b05867f02f8da3690efb8c36f82909f0a8801ccc4bfdc73cdecf5f9c470",
            "ns3_facodec_decoder_v2.bin": "e6a38d81916affae40a72f5517f39ebadeec4fefea67b074f21d4ec3a0156e3a",
        }
        self.model_files = [fetch(f"{base}/{name}", cache / "facodec-v2" / name, digest)
                            for name, digest in files.items()]
        self.encoder = FACodecEncoderV2(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
        self.decoder = FACodecDecoderV2(in_channels=256, upsample_initial_channel=1024, ngf=32,
                                         up_ratios=[5, 5, 4, 2], vq_dim=256, use_gr_x_timbre=True,
                                         use_gr_residual_f0=True, use_gr_residual_phone=True)
        for module, weights in zip((self.encoder, self.decoder), self.model_files):
            module.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
            module.eval()
        self.parameters = sum(parameter.numel() for module in (self.encoder, self.decoder)
                              for parameter in module.parameters())

    def encode(self, clip):
        wav = torch.from_numpy(resample(clip.audio, clip.rate, self.rate))[None, None, :]
        encoded = self.encoder(wav)
        prosody = self.encoder.get_prosody_feature(wav)
        _, codes, _, _, timbre = self.decoder(encoded, prosody, eval_vq=False, vq=True)
        return codes, timbre

    @torch.inference_mode()
    def prepare(self, speaker):
        if speaker.role == "source":
            return None
        return self.encode(speaker.ref)[1]

    @torch.inference_mode()
    def convert(self, source, source_ref, target_ref):
        codes, _ = self.encode(source)
        latents = self.decoder.vq2emb(codes, use_residual=False)
        return self.decoder.inference(latents, target_ref)[0, 0].float().numpy(), self.rate


def acoustics(clip):
    audio = parselmouth.Sound(clip.audio, sampling_frequency=clip.rate)
    pitch = audio.to_pitch(pitch_floor=65, pitch_ceiling=450).selected_array["frequency"]
    voiced = pitch[pitch > 0]
    if not voiced.size:
        raise RuntimeError(f"找不到有声帧：{clip.id}")
    formants = audio.to_formant_burg(maximum_formant=5500)
    centers = []
    for band in (1, 2, 3):
        values = np.array([formants.get_value_at_time(band, sample) for sample in formants.xs()])
        centers.append(float(np.nanmedian(values)))
    return float(np.median(voiced)), np.array(centers)


def dsp_convert(source, source_profile, target_profile):
    source_f0, source_formants = source_profile
    target_f0, target_formants = target_profile
    ratios = target_formants / source_formants
    usable = ratios[np.isfinite(ratios) & (ratios > 0)]
    formant_ratio = float(np.clip(np.median(usable), 0.75, 1.35)) if usable.size else 1.0
    pitch_ratio = float(np.clip(target_f0 / source_f0, 0.5, 2.0))
    audio = parselmouth.Sound(source.audio, sampling_frequency=source.rate)
    result = praat(audio, "Change gender", 65.0, 450.0, formant_ratio, source_f0 * pitch_ratio, 1.0, 1.0)
    return result.values[0].astype(np.float32), int(result.sampling_frequency)


def embed(encoder, audio, rate):
    validate_audio(audio)
    features = preprocess_wav(audio, source_sr=rate)
    if features.size < 16000:
        raise RuntimeError("嵌入评分在 VAD 后剩余不足 1 秒语音")
    return encoder.embed_utterance(features)


def cosine(left, right):
    score = float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))
    if not math.isfinite(score):
        raise RuntimeError("说话人余弦相似度非有限值")
    return float(np.clip(score, -1, 1))


def listening_segment(audio, rate):
    wav = resample(audio, rate, SAMPLE_RATE)
    rms = np.sqrt(np.mean(wav ** 2))
    gain = min(0.10 / max(rms, 1e-8), 0.95 / max(np.max(np.abs(wav)), 1e-8))
    return wav * gain


def measure(model, speakers, encoder):
    embeddings = {speaker.id: embed(encoder, speaker.heldout.audio, speaker.heldout.rate)
                  for speaker in speakers}
    controls = {speaker.id: acoustics(speaker.ref) for speaker in speakers}
    profiles = {}
    enrollment = {}
    for speaker in speakers:
        start = perf_counter()
        profiles[speaker.id] = model.prepare(speaker)
        if model.device == "mps":
            torch.mps.synchronize()
        enrollment[speaker.id] = perf_counter() - start

    rows = []
    wavs = {}
    for source in (speaker for speaker in speakers if speaker.role == "source"):
        for target in (speaker for speaker in speakers if speaker.role == "target"):
            start = perf_counter()
            neural, neural_rate = model.convert(source.heldout, profiles[source.id], profiles[target.id])
            if model.device == "mps":
                torch.mps.synchronize()
            neural_seconds = perf_counter() - start
            start = perf_counter()
            dsp, dsp_rate = dsp_convert(source.heldout, controls[source.id], controls[target.id])
            dsp_seconds = perf_counter() - start
            score_target = embeddings[target.id]
            file = f"listen_{source.id}_to_{target.id}.wav"
            row = {"file": file, "source": source.id, "source_sex": source.sex,
                   "target": target.id, "target_sex": target.sex,
                   "input_seconds": len(source.heldout.audio) / source.heldout.rate,
                   "source_cosine": cosine(embeddings[source.id], score_target),
                   "neural_cosine": cosine(embed(encoder, neural, neural_rate), score_target),
                   "dsp_cosine": cosine(embed(encoder, dsp, dsp_rate), score_target),
                   "neural_seconds": neural_seconds, "dsp_seconds": dsp_seconds}
            rows.append(row)
            audio = [(target.heldout.audio, target.heldout.rate), (source.heldout.audio, source.heldout.rate),
                     (neural, neural_rate), (dsp, dsp_rate)]
            gap = np.zeros(round(SAMPLE_RATE * GAP_SECONDS), dtype=np.float32)
            segments = [listening_segment(*part) for part in audio]
            row["segment_frames"] = [len(segment) for segment in segments]
            wavs[file] = np.concatenate([segments[0], gap, segments[1], gap, segments[2], gap, segments[3]])
            print(f"完成 {source.id} → {target.id} | 神经 {neural_seconds:.2f} 秒 | DSP {dsp_seconds:.2f} 秒", flush=True)
    return rows, wavs, enrollment


def report(output, speakers, model, rows, wavs, enrollment, failures, warmup_seconds):
    attribution = [{"speaker": speaker.id, "sex": speaker.sex, "reader": speaker.reader, "role": speaker.role,
                    "reference": speaker.ref.id, "reference_seconds": len(speaker.ref.audio) / speaker.ref.rate,
                    "heldout": speaker.heldout.id, "heldout_seconds": len(speaker.heldout.audio) / speaker.heldout.rate,
                    "enroll_seconds": enrollment[speaker.id]} for speaker in speakers]
    files = {path.name: path.stat().st_size for path in model.model_files}
    info = {"model": model.name, "license": model.license, "device": model.device,
            "environment": f"{platform.platform()} / Python {platform.python_version()} / Torch {torch.__version__}",
            "parameters": model.parameters, "model_files_bytes": files, "model_bytes": sum(files.values()),
            "evaluation_weights_bytes": Path(sys.modules[VoiceEncoder.__module__].__file__).with_name("pretrained.pt").stat().st_size,
            "model_setup_seconds": warmup_seconds, "failures": failures,
            "dataset": DATASET, "dataset_license": "CC BY 4.0", "gap_seconds": GAP_SECONDS,
            "sample_rate": SAMPLE_RATE, "speakers": attribution, "pairs": rows}
    lines = ["# 神经变声云测", "", f"- 环境：{info['environment']}",
             f"- 模型：{model.name}，{model.license}，设备 {model.device}，参数 {model.parameters:,} 个。",
             f"- 转换模型文件：{info['model_bytes']:,} 字节（{info['model_bytes'] / 2**20:.2f} MiB），"
             f"评估用 Resemblyzer 权重另计 {info['evaluation_weights_bytes']:,} 字节。",
             f"- 模型准备耗时（含首次下载）：{warmup_seconds:.2f} 秒。文件：{json.dumps(files)}",
             "- 原始语料：LibriSpeech test-clean，CC BY 4.0，Vassil Panayotov 等整理，来源 LibriVox。",
             "- 每人两段 5–10 秒真人朗读。首段建模，第二段作输入或目标盲评，尽量选不同章节。",
             "- 余弦由独立 Resemblyzer CPU 嵌入计算，三列都对同一目标留出段。余弦只衡量说话人接近程度。",
             "- 每对 WAV 按目标留出原声、源留出原声、神经转换、DSP 转换排列，段间 0.6 秒静音。"
             "试听统一重采样至 22.05 kHz，分别调节 RMS 并限制峰值；余弦直接用未做试听响度调整的音频。",
             "- DSP 是 Praat 基频和共振峰近似，保留时长。单段耗时包括波形处理，另列参考建模耗时，排除评分和写盘。",
             "", "| 源 → 目标 | 输入秒 | 源余弦 | 神经余弦 | DSP 余弦 | 神经秒 | DSP 秒 | 神经 RTF |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['source']}({row['source_sex']}) → {row['target']}({row['target_sex']}) | "
                     f"{row['input_seconds']:.2f} | {row['source_cosine']:.4f} | {row['neural_cosine']:.4f} | "
                     f"{row['dsp_cosine']:.4f} | {row['neural_seconds']:.3f} | {row['dsp_seconds']:.3f} | "
                     f"{row['neural_seconds'] / row['input_seconds']:.3f} |")
    lines.extend(["", "| 说话人 | 性别 / 角色 | LibriVox 读者 | 参考录音（秒） | 留出录音（秒） | 建模秒 |",
                  "|---|---|---|---|---|---:|"])
    for item in attribution:
        lines.append(f"| {item['speaker']} | {item['sex']} / {item['role']} | {item['reader']} | "
                     f"{item['reference']} ({item['reference_seconds']:.2f}) | "
                     f"{item['heldout']} ({item['heldout_seconds']:.2f}) | {item['enroll_seconds']:.3f} |")
    lines.extend(["", "来源 [OpenSLR SLR12](https://www.openslr.org/12) · "
                  "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · "
                  "[OpenVoice](https://github.com/myshell-ai/OpenVoice) · "
                  "[Resemblyzer](https://github.com/resemble-ai/Resemblyzer) · "
                  "[FACodec V2](https://huggingface.co/Amphion/naturalspeech3_facodec)", ""])
    if failures:
        lines.extend(["尝试失败及降级记录", "", *(f"- {entry}" for entry in failures), ""])
    for name, audio in wavs.items():
        sf.write(output / name, audio, SAMPLE_RATE, subtype="PCM_16")
    (output / "results.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "report.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "auto"), default="cpu")
    parser.add_argument("--model", choices=("auto", "openvoice", "facodec"), default="auto")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(1234)
    speakers = select_samples(args.cache)
    encoder = VoiceEncoder(device="cpu", verbose=False)
    failures = []
    attempts = []
    if args.model in ("auto", "openvoice"):
        if args.device != "cpu" and torch.backends.mps.is_available():
            attempts.append((OpenVoice, "mps"))
        elif args.device == "mps":
            failures.append("本机 MPS 不可用，改用 CPU。")
        attempts.append((OpenVoice, "cpu"))
    if args.model in ("auto", "facodec"):
        attempts.append((FACodec, "cpu"))
    for implementation, device in attempts:
        try:
            start = perf_counter()
            model = implementation(args.cache, device) if implementation is OpenVoice else implementation(args.cache)
            setup = perf_counter() - start
            rows, wavs, enrollment = measure(model, speakers, encoder)
        except Exception as error:
            failures.append(f"{implementation.name} / {device}：{type(error).__name__}: {error}")
            traceback.print_exc()
            model = None
            continue
        report(args.out, speakers, model, rows, wavs, enrollment, failures, setup)
        print(f"NEURAL_VC_DONE {len(rows)} 对", flush=True)
        return
    (args.out / "report.txt").write_text("\n\n".join(failures), encoding="utf-8")
    raise SystemExit("神经推理失败，详情见 report.txt 和 benchmark.log")


if __name__ == "__main__":
    main()
