from dataclasses import dataclass
import hashlib
import math
import shutil
from time import sleep
import urllib.request

import librosa
import numpy as np
from resemblyzer import preprocess_wav

DATASET = "https://www.openslr.org/resources/12/test-clean.tar.gz"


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


@dataclass(frozen=True)
class Clip:
    id: str
    chapter: str
    audio: np.ndarray
    rate: int


def resample(audio, rate, target_rate):
    if rate == target_rate:
        return audio
    return librosa.resample(audio, orig_sr=rate, target_sr=target_rate)


def validate_audio(audio):
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-4:
        raise RuntimeError("生成了空白或非有限值音频")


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
