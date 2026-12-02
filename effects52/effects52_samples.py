"""Prepare three fixed LibriSpeech utterances and their original references."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time
import urllib.request

import numpy as np
import soundfile as sf


URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"
ARCHIVE_MD5 = "32fa31d27d2e1cad72775fee3f4849a9"
SAMPLES = (
    ("male", "61-70970-0025", "Paul-Gabriel Wiener", "M"),
    ("female", "121-123859-0004", "Nikolle Doolin", "F"),
    ("light_noise", "260-123440-0010", "Brad Bush", "M"),
)
NOISE_SEED = 5203
SNR_DB = 24


def checksum(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def fetch(archive):
    if archive.is_file() and checksum(archive, "md5") == ARCHIVE_MD5:
        return
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_suffix(".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(URL, timeout=70) as response, partial.open("wb") as target:
                shutil.copyfileobj(response, target, length=1024 * 1024)
            if checksum(partial, "md5") != ARCHIVE_MD5:
                raise OSError("LibriSpeech test-clean 校验失败")
            partial.replace(archive)
            return
        except (OSError, EOFError):
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def prepare(archive, out):
    fetch(archive)
    out.mkdir(parents=True, exist_ok=True)
    needed = {}
    for _, utterance, _, _ in SAMPLES:
        speaker, chapter, _ = utterance.split("-")
        prefix = f"LibriSpeech/test-clean/{speaker}/{chapter}"
        needed[f"{prefix}/{utterance}.flac"] = utterance
        needed[f"{prefix}/{speaker}-{chapter}.trans.txt"] = utterance
    recordings, references = {}, {}
    with tarfile.open(archive, "r|gz") as bundle:
        for member in bundle:
            path = PurePosixPath(member.name)
            utterance = needed.get(path.as_posix())
            if not utterance or not member.isfile():
                continue
            data = bundle.extractfile(member).read()
            if path.suffix == ".flac":
                recordings[utterance] = sf.read(io.BytesIO(data), dtype="float64")
            else:
                references.update(line.split(maxsplit=1) for line in data.decode("utf-8").splitlines() if line)
            if all(uid in recordings and uid in references for _, uid, _, _ in SAMPLES):
                break

    manifest = []
    for key, utterance, reader, sex in SAMPLES:
        audio, sr = recordings[utterance]
        if audio.ndim != 1 or sr != 16000 or not 4 * sr <= len(audio) <= 12 * sr:
            raise ValueError(f"样本格式或时长超出预期：{utterance}")
        changes = "FLAC 转 16-bit PCM WAV，保留采样率和电平"
        if key == "light_noise":
            noise = np.random.default_rng(NOISE_SEED).standard_normal(len(audio))
            noise -= noise.mean()
            ratio = np.linalg.norm(audio) / np.linalg.norm(noise) / (10 ** (SNR_DB / 20))
            audio = audio + noise * ratio
            changes += f"，混入固定种子 {NOISE_SEED} 的白噪声（整段信噪比 +{SNR_DB} dB）"
        if np.max(np.abs(audio)) >= 1:
            raise ValueError(f"样本准备产生满幅：{utterance}")
        wav = out / f"{key}.wav"
        sf.write(wav, audio, sr, subtype="PCM_16")
        manifest.append(dict(id=key, utterance=utterance, reader=reader, sex=sex,
                             file=wav.name, reference=references[utterance],
                             sample_rate=sr, frames=len(audio), sha256=checksum(wav), changes=changes))
    (out / "samples.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    bullets = "\n".join(f"- `{s['file']}` · {s['reader']}（{s['sex']}）· `{s['utterance']}` · {s['changes']}" for s in manifest)
    (out / "LICENSE.md").write_text(
        "# 真人朗读样本许可\n\n"
        "录音来自 LibriSpeech ASR Corpus 的 test-clean，由 Vassil Panayotov、Guoguo Chen、Daniel Povey、Sanjeev Khudanpur 整理，"
        "原录音为 LibriVox 朗读。样本与语料参考转录按 CC BY 4.0 提供。"
        "[OpenSLR SLR12](https://www.openslr.org/12) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)\n\n"
        f"{bullets}\n\n原始片段编号、参考转录及 WAV SHA-256 见 `samples.json`。\n",
        encoding="utf-8",
    )
    print(f"已准备 {len(manifest)} 段真人样本", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.out)
