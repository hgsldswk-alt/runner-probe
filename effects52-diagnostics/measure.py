"""Run the existing waveform and WER measurements on exploratory renders."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download

import effects52_metrics as audit


samples, audio, output = map(Path, sys.argv[1:])
manifest = json.loads((samples / "samples.json").read_text(encoding="utf-8"))
references = {}
for item in manifest:
    if hashlib.sha256((samples / item["file"]).read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(item["id"])
    references[item["id"]] = item["reference"]

paths = sorted(audio.glob("*.m4a"))
rows = {}
for path in paths:
    waveform, rate, _, _ = audit.decode(path)
    rows[path.stem] = audit.signal_metrics(waveform, rate)
    if "__old" in path.stem or path.stem.startswith("synth__"):
        print(path.stem, rows[path.stem]["click_times_s"], flush=True)
(output / "waveform.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")

snapshot = snapshot_download(
    audit.MODELS["base.en"], revision="3d3d5dee26484f91867d81cb899cfcf72b96be6c",
    allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.*"],
)
model = WhisperModel(snapshot, device="cpu", compute_type="int8", cpu_threads=1, num_workers=4)


def score(path):
    waveform, rate, _, _ = audit.decode(path)
    result = audit.speech_metrics(waveform, rate, references[path.stem.rsplit("__", 1)[1]], {"base.en": model})
    return path.stem, result["base.en"]


with ThreadPoolExecutor(max_workers=4) as workers:
    for key, result in workers.map(score, (path for path in paths if "__old" not in path.stem)):
        rows[key]["base.en"] = result
        print(key, f"{result['wer']:.1%}", flush=True)

(output / "variants.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
