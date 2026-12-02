"""Run the app's Swift voice engine and score the original 12 pairs on macOS."""

import argparse
import csv
import json
from pathlib import Path
import platform
from statistics import mean, median
import subprocess
import sys


APP = Path(__file__).resolve().parents[2]
TOTAL = APP.parent / "App总控" / "工具"
LISTEN_PAIRS = {"source_m_to_adult_f", "source_f_to_child", "source_m_to_elder"}


def write_listening(out, pair, source, target, actual, rate, loudness, resample):
    import numpy as np
    import soundfile as sf

    clips = [resample(target.heldout.audio, target.heldout.rate, rate),
             resample(source.heldout.audio, source.heldout.rate, rate), actual]
    silence = np.zeros(round(.6 * rate), dtype=np.float32)
    segments = []
    checks = []
    start = 0
    for clip in clips:
        adjusted = clip * 10 ** ((-24 - loudness(clip, rate)) / 20)
        level = loudness(adjusted, rate)
        peak = float(np.max(np.abs(adjusted)))
        if peak >= 1 or abs(level + 24) > .05:
            raise ValueError(f"Listening normalization failed for {pair}: {level:.4f} LUFS, peak {peak:.4f}")
        checks.append({"start_frame": start, "frames": len(clip), "lufs": level, "peak": peak})
        segments.append(adjusted)
        start += len(clip) + len(silence)
    audio = np.concatenate((segments[0], silence, segments[1], silence, segments[2]))
    folder = out / "试听"
    folder.mkdir(exist_ok=True)
    sf.write(folder / f"{pair}.wav", audio, rate, subtype="PCM_24")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prototype", type=Path, default=TOTAL / "神经变声云测")
    parser.add_argument("--baseline", type=Path, default=TOTAL / "_效果云测/神经变声2/CoreML同批/逐段指标.csv")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=APP / "build/神经引擎接入")
    parser.add_argument("--python-matched-source", action="store_true")
    args = parser.parse_args()
    if platform.system() != "Darwin":
        parser.error("The Swift Core ML benchmark requires macOS.")

    sys.path.insert(0, str(args.prototype.resolve()))
    from round2 import RATE, VoiceEncoder, WhisperModel, audio_metrics, embed, loudness, resample, select_fixtures
    import soundfile as sf
    import torch

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    work = args.cache.resolve() / "swift"
    work.mkdir(parents=True, exist_ok=True)
    audio_dir = args.out.resolve() / "音频"
    audio_dir.mkdir(exist_ok=True)
    resources = APP / "VoiceEngineResources"
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(resources / "Reference.mlpackage"), str(work)], check=True)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(resources / "Converter.mlpackage"), str(work)], check=True)
    binary = work / "voice-render"
    subprocess.run(["swiftc", "-O", "-target", f"{platform.machine()}-apple-macosx14.0",
                    str(APP / "Shared/VoiceEngine.swift"), str(APP / "Shared/LoudnessMeter.swift"),
                    str(Path(__file__).with_name("main.swift")), "-o", str(binary)], check=True)

    fixtures = select_fixtures(args.cache.resolve())
    sources = [item for item in fixtures if item.role == "source"]
    targets = [item for item in fixtures if item.role == "target"]
    assert len(sources) == 2 and len(targets) == 6
    comparator = None
    if args.python_matched_source:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from python_reference import PythonReference
        from round2_opt import spectral_repair
        comparator = PythonReference(work, RATE, sources, targets, resample, spectral_repair)
    baseline = {}
    with args.baseline.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            baseline[(row["source"], row["target"])] = row
    assert len(baseline) == 12

    files = {}
    for item in fixtures:
        ref = work / f"{item.id}_reference.wav"
        sf.write(ref, resample(item.ref.audio, item.ref.rate, RATE), RATE, subtype="FLOAT")
        files[item.id] = ref
    pairs = {}
    manifest = []
    for source in sources:
        wav = work / f"{source.id}.wav"
        sf.write(wav, resample(source.heldout.audio, source.heldout.rate, RATE), RATE, subtype="FLOAT")
        for target in targets:
            pair = f"{source.id}_to_{target.id}"
            pairs[pair] = (source, target)
            manifest.append({"id": pair, "source": str(wav), "sourceReference": str(files[source.id]),
                             "targetReference": str(files[target.id])})
    spec = work / "pairs.json"
    spec.write_text(json.dumps(manifest), encoding="utf-8")
    subprocess.run([str(binary), str(work), str(spec), str(audio_dir)], check=True)
    timing = json.loads((audio_dir / "timing.json").read_text(encoding="utf-8"))
    assert len(timing) == 12 and set(pairs) == {item["id"] for item in timing}

    voice = VoiceEncoder(device="cpu")
    asr = WhisperModel("tiny", device="cpu", compute_type="int8", cpu_threads=3,
                       download_root=str(args.cache.resolve() / "whisper"))
    heldout = {item.id: embed(voice, item.heldout.audio, item.heldout.rate) for item in fixtures}
    rows = []
    listening = {}
    for run in timing:
        pair = run["id"]
        source, target = pairs[pair]
        original = loudness(resample(source.heldout.audio, source.heldout.rate, RATE), RATE)
        controls = (source, heldout[target.id], heldout[source.id], voice, asr, original)
        actual, rate = sf.read(audio_dir / f"{pair}.wav", dtype="float32")
        equivalent, enrolled_rate = sf.read(audio_dir / f"{pair}_enrolled.wav", dtype="float32")
        assert rate == enrolled_rate == RATE and len(actual) == run["frameCount"] == len(equivalent)
        result = audio_metrics(actual, rate, *controls)
        controlled = audio_metrics(equivalent, enrolled_rate, *controls)
        if pair in LISTEN_PAIRS:
            listening[pair] = write_listening(args.out, pair, source, target, actual, rate, loudness, resample)
        previous = baseline[(source.id, target.id)]
        python_score = float(previous["target_cosine"])
        row = {"source": source.id, "target": target.id, "swift_seconds": run["seconds"],
                     "frame_error": len(actual) - run["framesInSource"], "python_coreml_cosine": python_score,
                     "python_optimized_cosine": float(previous["torch_int8_target_cosine"]),
                     "swift_cosine_delta": result["target_cosine"] - python_score,
                     "swift_enrolled_cosine": controlled["target_cosine"],
                     "swift_enrolled_delta": controlled["target_cosine"] - python_score,
                     "swift_enrolled_wer": controlled["wer"], **result}
        if comparator is not None:
            from benchmark import cosine
            python_audio = comparator.convert(source, target)
            matched = cosine(embed(voice, python_audio, RATE), heldout[target.id])
            row.update(python_matched_source_cosine=matched, swift_matched_source_delta=result["target_cosine"] - matched)
        rows.append(row)
    with (args.out / "逐段指标.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "platform": platform.platform(),
        "pairs": len(rows),
        "target_cosine": mean(row["target_cosine"] for row in rows),
        "wer": mean(row["wer"] for row in rows),
        "pooled_wer": sum(row["wer_errors"] for row in rows) / sum(row["truth_words"] for row in rows),
        "clipped_samples": sum(row["clip_samples"] for row in rows),
        "max_frame_error": max(abs(row["frame_error"]) for row in rows),
        "max_loudness_diff_lu": max(abs(row["loudness_diff_db"]) for row in rows),
        "mean_coreml_delta": mean(row["swift_cosine_delta"] for row in rows),
        "mean_optimized_delta": mean(row["target_cosine"] - row["python_optimized_cosine"] for row in rows),
        "max_pair_delta": max(abs(row["swift_cosine_delta"]) for row in rows),
        "mean_absolute_coreml_delta": mean(abs(row["swift_cosine_delta"]) for row in rows),
        "max_controlled_pair_delta": max(abs(row["swift_enrolled_delta"]) for row in rows),
        "median_seconds": median(row["swift_seconds"] for row in rows),
        "min_seconds": min(row["swift_seconds"] for row in rows),
        "max_seconds": max(row["swift_seconds"] for row in rows),
    }
    model_sizes = {name: sum(p.stat().st_size for p in (work / f"{name}.mlmodelc").rglob("*") if p.is_file())
                   for name in ("Reference", "Converter")}
    compiled_bytes = sum(model_sizes.values())
    summary["compiled_model_bytes"] = compiled_bytes
    summary["compiled_model_sizes"] = model_sizes
    summary["fixtures"] = [item.metadata() for item in fixtures]
    summary["listening"] = {"sample_rate": RATE, "gap_frames": round(.6 * RATE), "segments": listening}
    summary["matched_original_baseline"] = (abs(summary["mean_coreml_delta"]) <= .02
                                            and abs(summary["mean_optimized_delta"]) <= .02)
    parity = summary["matched_original_baseline"]
    if comparator is not None:
        summary["python_matched_source_cosine"] = mean(row["python_matched_source_cosine"] for row in rows)
        summary["mean_matched_source_delta"] = mean(row["swift_matched_source_delta"] for row in rows)
        summary["max_matched_source_delta"] = max(abs(row["swift_matched_source_delta"]) for row in rows)
        parity = summary["max_matched_source_delta"] <= .02
    summary["passed"] = (summary["target_cosine"] >= .70 and summary["wer"] <= .08
                         and summary["pooled_wer"] <= .08 and summary["clipped_samples"] == 0
                         and summary["max_frame_error"] <= 1 and summary["max_loudness_diff_lu"] <= 1
                         and parity
                         and summary["max_controlled_pair_delta"] <= .02 and 0 < compiled_bytes <= 50_000_000)
    encoded = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (args.out / "汇总.json").write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
