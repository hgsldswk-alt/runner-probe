"""Score final App AAC exports and write the acceptance table and per-clip evidence."""

import argparse
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
from statistics import mean, median
import unicodedata


MODELS = {"tiny.en": "Systran/faster-whisper-tiny.en", "base.en": "Systran/faster-whisper-base.en"}
WER_LIMIT = 0.15
LUFS_LIMIT = 1.0
HF_HZ = 4000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_aac_timing(priming, padding, valid, declared, decoded):
    possible_lengths = {valid, valid + priming, valid + padding, valid + priming + padding}
    if valid < 1 or priming < 0 or padding < 0 or declared not in possible_lengths or decoded not in possible_lengths:
        raise ValueError("AAC iTunSMPB 的有效帧、预滚或尾补齐与实际文件不符")
    return dict(playback_frames=valid, timing_basis="iTunSMPB", aac_priming_frames=priming,
                aac_padding_frames=padding, container_frames=declared)


def playback_timing(stream, metadata, decoded_frames):
    rate = stream.codec_context.sample_rate
    declared = round(stream.duration * stream.time_base * rate) if stream.duration is not None else None
    tag = next((value for key, value in metadata.items() if key.lower() == "itunsmpb"), None)
    if tag and stream.codec_context.name == "aac":
        _, priming, padding, valid, *_ = tag.split()
        priming, padding, valid = (int(value, 16) for value in (priming, padding, valid))
        return checked_aac_timing(priming, padding, valid, declared, decoded_frames)
    valid = min(decoded_frames, declared) if declared else decoded_frames
    return dict(playback_frames=valid, timing_basis="decoded PCM", container_frames=declared)


def decode(path):
    import av
    import numpy as np

    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        rate = stream.codec_context.sample_rate
        channels = len(stream.layout.channels)
        resampler = av.AudioResampler(format="fltp", layout=stream.layout.name, rate=rate)
        parts = [frame.to_ndarray() for source in container.decode(stream) for frame in resampler.resample(source)]
        parts.extend(frame.to_ndarray() for frame in resampler.resample(None))
        if not parts:
            raise ValueError(f"解码无音频：{path.name}")
        audio = np.concatenate(parts, axis=1).T
        timing = playback_timing(stream, container.metadata, len(audio))
    # 保留声学扫描用的解码结果。时长单独按有效播放帧计算。
    decoded_frames = len(audio)
    duration_frames = timing["container_frames"]
    if duration_frames is not None and 0 < duration_frames < decoded_frames:
        audio = audio[:duration_frames]
    if audio.shape[1] != channels or not np.isfinite(audio).all():
        raise ValueError(f"解码声道或数值异常：{path.name}")
    return audio, rate, decoded_frames, timing


def click_times(audio, rate):
    import numpy as np
    from scipy.ndimage import uniform_filter1d

    # 差分检出突发尖峰，比较同通道邻近背景，合并短脉冲的起落沿及多声道重复检测。
    difference = np.abs(np.diff(audio.astype(np.float64), axis=0))
    core = max(3, round(rate * 0.0005) | 1)
    surround = max(7, round(rate * 0.012) | 1)
    power = np.square(difference)
    local = uniform_filter1d(power, surround, axis=0, mode="nearest") * surround
    center = uniform_filter1d(power, core, axis=0, mode="nearest") * core
    floor = np.sqrt(np.maximum(0, (local - center) / (surround - core)))
    hit = (difference >= np.maximum(0.018, 9 * floor)) & (power >= 0.5 * center)
    points = np.flatnonzero(hit.any(axis=1)) + 1
    if not len(points):
        return []
    groups = np.split(points, np.flatnonzero(np.diff(points) > round(rate * 0.003)) + 1)
    return [round(int(group[0]) / rate, 6) for group in groups if group[-1] - group[0] <= rate * 0.003]


def signal_metrics(audio, rate):
    import numpy as np
    import parselmouth
    import pyloudnorm
    from scipy.signal import welch

    loudness = float(pyloudnorm.Meter(rate).integrated_loudness(audio))
    frequencies, power = welch(audio, fs=rate, nperseg=min(2048, len(audio)), axis=0)
    hearing = (frequencies >= 20) & (frequencies <= 20000)
    total = float(power[hearing].sum())
    mono = audio.mean(axis=1, dtype=np.float64)
    harmonicity = parselmouth.Sound(mono, sampling_frequency=rate).to_harmonicity_ac(
        time_step=0.01, minimum_pitch=60, silence_threshold=0.1, periods_per_window=4.5,
    ).values.ravel()
    voiced = harmonicity[np.isfinite(harmonicity) & (harmonicity > -200)]
    clicks = click_times(audio, rate)
    return {
        "frames": len(audio), "rate": rate, "channels": audio.shape[1], "seconds": len(audio) / rate,
        "peak": float(np.max(np.abs(audio))), "clipped": int(np.count_nonzero(np.abs(audio) >= 1.0)),
        "lufs": loudness if math.isfinite(loudness) else None, "clicks": len(clicks), "click_times_s": clicks,
        "hf_ratio": float(power[hearing & (frequencies >= HF_HZ)].sum()) / total if total else None,
        "hnr_db": float(np.median(voiced)) if len(voiced) else None, "hnr_valid_frames": len(voiced),
    }


def words(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text)


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for index, ref in enumerate(reference, 1):
        current = [index]
        for column, got in enumerate(hypothesis, 1):
            current.append(min(previous[column] + 1, current[-1] + 1, previous[column - 1] + (ref != got)))
        previous = current
    return previous[-1]


def speech_metrics(audio, rate, reference, models):
    import numpy as np
    from scipy.signal import resample_poly

    mono = audio.mean(axis=1)
    divisor = math.gcd(rate, 16000)
    mono = resample_poly(mono, 16000 // divisor, rate // divisor).astype(np.float32)
    ref = words(reference)
    if not ref:
        raise ValueError("缺少有效的语料参考转录")
    results = {}
    for name, model in models.items():
        segments, _ = model.transcribe(mono, language="en", beam_size=5, temperature=0.0,
                                       vad_filter=False, condition_on_previous_text=False, without_timestamps=True)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        errors = edit_distance(ref, words(text))
        results[name] = {"text": text, "errors": errors, "words": len(ref), "wer": errors / len(ref)}
    return results


def measure(path, reference, models):
    audio, rate, decoded, timing = decode(path)
    result = signal_metrics(audio, rate)
    result.update(timing, decoded_frames=decoded, asr=speech_metrics(audio, rate, reference, models))
    return result


def compare(row, ref):
    out = row["metrics"]
    row["delta_lu"] = out["lufs"] - ref["lufs"] if out["lufs"] is not None and ref["lufs"] is not None else None
    row["duration_delta_ms"] = 1000 * (out["playback_frames"] / out["rate"] - ref["playback_frames"] / ref["rate"])
    row["target_error_frames"] = out["playback_frames"] - round(row["requestedSeconds"] * out["rate"])


def aggregate(preset, rows):
    good = [row for row in rows if "metrics" in row]
    signals = [row["metrics"] for row in good]
    failures = []
    if len(good) != len(rows):
        failures.append("渲染/测量")
    model_totals = {}
    for name in MODELS:
        readings = [metric["asr"][name] for metric in signals]
        if readings:
            total = sum(item["errors"] for item in readings) / sum(item["words"] for item in readings)
            model_totals[name] = {"pooled": total, "worst": max(item["wer"] for item in readings)}
    # 三段和两模型各自达标。汇总 WER 再提供总词数加权值。
    if any(score["worst"] > WER_LIMIT for score in model_totals.values()):
        failures.append("字错率")
    clipped = sum(x["clipped"] for x in signals) if signals else None
    if clipped:
        failures.append("削波")
    loudest = max((row for row in good if row["delta_lu"] is not None),
                  key=lambda row: abs(row["delta_lu"]), default=None)
    if any(row["delta_lu"] is None or abs(row["delta_lu"]) > LUFS_LIMIT for row in good):
        failures.append("响度差")
    speed = abs(preset["rate"] - 1) > 1e-6
    duration = max(good, key=lambda row: abs(row["duration_delta_ms"]), default=None)
    if not speed and any(abs(row["duration_delta_ms"]) > 1000 / row["metrics"]["rate"] + 1e-9 for row in good):
        failures.append("时长误差")
    if not speed and any(abs(row["target_error_frames"]) > 1 for row in good) and "时长误差" not in failures:
        failures.append("时长误差")
    clicks = sum(x["clicks"] for x in signals) if signals else None
    if clicks:
        failures.append("噼啪候选")
    high = [x["hf_ratio"] for x in signals if x["hf_ratio"] is not None]
    hnr = [x["hnr_db"] for x in signals if x["hnr_db"] is not None]
    return dict(preset=preset, failures=failures, valid=len(good), wer=model_totals, clipped=clipped,
                delta_lu=loudest["delta_lu"] if loudest else None,
                loudest_sample=loudest["sample"] if loudest else None,
                duration_delta_ms=duration["duration_delta_ms"] if duration else None,
                target_error_frames=max((abs(row["target_error_frames"]) for row in good), default=None),
                speed=speed, clicks=clicks, hf_ratio=mean(high) if high else None,
                hnr_db=median(hnr) if hnr else None, competitors="需真机录对手")


def tuning(row, clips):
    sound, issues = row["preset"], row["failures"]
    advice = []
    if "渲染/测量" in issues:
        broken = [clip["sample"] for clip in clips if "metrics" not in clip]
        advice.append(f"先按 `metrics.json` 的报错重现 {', '.join(broken)}，检查 AVAudioUnit 或 AAC 导出失败点")
    if "字错率" in issues:
        worst = max((clip for clip in clips if "metrics" in clip),
                    key=lambda clip: max(a["wer"] for a in clip["metrics"]["asr"].values()))
        if sound["reversed"]:
            advice.append("倒放必然破坏正向词序。保留倒放特色时，可另用反转恢复后的音频验证内容完整性")
        else:
            controls = []
            if sound["grit"] >= 10:
                controls.append(f"失真湿度 {sound['grit']:g}% 先降至 {round(sound['grit'] * 0.65)}%")
            if sound["room"] >= 20:
                controls.append(f"混响 {sound['room']:g}% 先降至 {round(sound['room'] * 0.7)}%")
            if sound["delay"] >= 15:
                controls.append(f"延迟湿度 {sound['delay']:g}% 先降至 {round(sound['delay'] * 0.65)}%")
            if sound["high"] < 4000:
                controls.append(f"低通 {sound['high']:g} Hz 先上调 20%")
            if sound["low"] >= 300:
                controls.append(f"高通 {sound['low']:g} Hz 先下调 20%")
            if abs(sound["pitch"]) >= 150:
                controls.append(f"移调 {sound['pitch']:+g} 音分先移近零 20%")
            if row["speed"]:
                controls.append(f"速率 {sound['rate']:.2f}× 先向 1.00× 收近一半")
            if sound["wobble"] >= 40 or sound["tremolo"] >= 0.2:
                controls.append("先把音高或音量调制深度降 25%")
            if not controls:
                controls.append("逐级旁通效果单元，定位辅音损失后再降低对应单元力度")
            advice.append(f"字错率优先复测 {worst['sample']}。" + "，再试".join(controls[:2]))
    if "削波" in issues:
        advice.append("软膝限幅前先留 1 dB 额外余量，验证 AAC 解码峰值后复跑响度")
    if "响度差" in issues:
        delta = row["delta_lu"]
        if delta is None:
            advice.append("先定位无有效整段响度的输出，检查静音、增益和编码链")
        else:
            advice.append(f"先核对 {row['loudest_sample']} 的 {delta:+.2f} LU，按交付声道布局试 K 加权响度匹配，"
                          f"在编码前试补偿 {-delta:+.1f} dB，再复查三段和限幅余量")
    if "时长误差" in issues:
        advice.append("核对目标帧、AAC 容器播放帧及尾部补齐，确保补齐帧未进入播放时长")
    if "噼啪候选" in issues:
        offender = max((clip for clip in clips if "metrics" in clip), key=lambda clip: clip["metrics"]["clicks"])
        time = offender["metrics"]["click_times_s"][0]
        setting = "先试 5–10 ms 参数平滑" if sound["wobble"] or sound["tremolo"] else "先查效果块衔接或做短交叉淡化"
        advice.append(f"检查 {offender['sample']} 的 {time:.3f} s 波形和原声，确认突变后{setting}")
    return "。".join(advice)


def mark(value, fmt):
    return "—" if value is None else format(value, fmt)


def write_report(path, results, names):
    rows = results["effects"]
    counts = Counter(issue for row in rows for issue in row["failures"])
    ordered = sorted(rows, key=lambda row: (-len(row["failures"]), row["preset"]["id"]))
    source = results["source"]
    lines = ["# 变声器 52 个音效 · 客观验收", "",
             f"**通过 {sum(not r['failures'] for r in rows)}/{len(rows)}，未通过 {sum(bool(r['failures']) for r in rows)}/{len(rows)}。** "
             f"完成测量 {sum(r['valid'] for r in rows)}/{len(results['clips'])} 个组合。",
             "同一音效可以同时命中多项。" + "、".join(f"{issue} {count} 项" for issue, count in counts.items()) + "。" if counts else "各项门槛均通过。",
             "", f"运行环境为 {results['system']}。Swift 驱动直接调用 App 的 `AudioDSP.render(settings:)`，"
             "使用最终 AAC 导出，含 App 自带的 RMS 补偿与软限幅。" + (f"[GitHub 运行]({results['run_url']})" if results['run_url'] else ""),
             "", "| 不过线项 | 音效 | 字错率 tiny/base | 削波 | 响度差 | 时长误差 | 噼啪 | 高频占比 | HNR | 和对手比 | 判定 |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for row in ordered:
        eid = row["preset"]["id"]
        wer = " / ".join(f"{score['worst']:.1%}（{score['pooled']:.1%}）" for score in row["wer"].values()) or "—"
        duration = mark(row["duration_delta_ms"], "+.3f") + " ms" if row["duration_delta_ms"] is not None else "—"
        if row["speed"]:
            target = row["target_error_frames"]
            duration = f"变速 {row['preset']['rate']:.2f}×，豁免（目标帧差 {target}）" if target is not None else "变速，豁免"
        values = ["、".join(row["failures"]) or "—", f"{names.get(eid, eid)} (`{eid}`)", wer,
                  mark(row["clipped"], "d"), mark(row["delta_lu"], "+.2f"), duration,
                  mark(row["clicks"], "d"), mark(row["hf_ratio"], ".2%"), mark(row["hnr_db"], ".2f"),
                  row["competitors"], "未通过" if row["failures"] else "通过"]
        lines.append("| " + " | ".join(values) + " |")
    lines += ["", "## 未通过音效的调参建议", ""]
    for row in ordered:
        if row["failures"]:
            eid = row["preset"]["id"]
            lines.append(f"- **{names.get(eid, eid)}（`{eid}`）** · {row['advice']}。")
    if not counts:
        lines.append("本次无未通过项。")
    lines += ["", "## 样本基线与判定口径", "",
              "| 样本 | LibriSpeech ID | 时长 | 原声字错率 tiny/base | 原声响度 LUFS | 原声噼啪候选 |",
              "|---|---|---:|---:|---:|---:|"]
    for sample in results["samples"]:
        s = source[sample["id"]]
        wer = " / ".join(f"{item['wer']:.1%}" for item in s["asr"].values())
        lines.append(f"| `{sample['id']}` | `{sample['utterance']}` | {s['seconds']:.3f} s | {wer} | {s['lufs']:.2f} | {s['clicks']} |")
    baseline = [f"`{sample}` 的 {name} 为 {asr['wer']:.1%}" for sample, value in source.items()
                for name, asr in value["asr"].items() if asr["wer"] > WER_LIMIT]
    if baseline:
        lines += ["", "原声已超过 15% 的组合为" + "、".join(baseline) + "。这会影响对预设可懂度的归因。"]
    lines += ["", "- 字错率（WER）对原语料参考转录算词级编辑距离。表中为每模型的最差段（括号为按参考词数合并后的总体值）。"
              "Tiny.en 和 Base.en 的各段均需 ≤15%。原声基线保留。英语朗读样本共三段。"
              "[faster-whisper](https://github.com/SYSTRAN/faster-whisper)",
              "- 削波按浮点解码中 `abs(sample) ≥ 1` 的跨声道采样数，三段求和，目标 0。响度差为最差段的输出减输入，"
              "测 BS.1770 K 加权积分响度，保留文件声道（源单声道、导出立体声），单位 LU，数值等同 dB 差，绝对值目标 ≤1。"
              "[pyloudnorm](https://github.com/csteinmetz1/pyloudnorm)",
              "- AAC 播放时长按 `iTunSMPB` 的有效 PCM 帧，并与 AAC 包与解码帧数交叉校验。非变速显示三段中绝对值最大的差，"
              "容许 1 个输出采样帧舍入。`rate ≠ 1` 的时长豁免，目标帧差仅供核对。其他指标沿用云端的浮点解码，"
              "该解码去掉 AAC 预滚，保留文件的编码尾补齐。",
              "- 噼啪为短脉冲候选，目标 0。逐通道差分至少 0.018 FS 并达 12 ms 邻域差分 RMS 的 9 倍，"
              "排除中心 0.5 ms 并要求尖峰集中，3 ms 内合并。原声爆破音、刻意失真和 AAC 编码也可能触发，详情记录候选时间点。",
              "- 高频占比按各声道 Welch 功率求和，4–20 kHz（受奈奎斯特上限限制）占 20 Hz–20 kHz 的比例，三段取均值。"
              "HNR 用 Praat 自相关在合并声道上计算，先取每段有效帧中位数，再取三段中位数。两项暂作描述，等同源对手样本到齐再定比较线。"
              "[Praat Harmonicity](https://www.fon.hum.uva.nl/praat/manual/Sound__To_Harmonicity__ac____.html)",
              "- `metrics.json` 和 `renders.json` 保留逐模型转录、原始数值和 App 渲染清单。实际导出在 GitHub 对应运行的 `effects52-evidence` 产物。", "",
              "## 竞品取证", "",
              "- Voice Changer Plus 的官网和商店页列出功能，官网引用第三方视频，未找到可单独测量的官方音效文件。"
              "[Arf Software](https://arfsoftware.com/) · [App Store](https://apps.apple.com/us/app/voice-changer-plus/id339440515)",
              "- Voice Changer - Audio Effects（One Pixel Studio）的商店页列出同名音效，未找到可单独测量的官方音效文件。"
              "[App Store](https://apps.apple.com/us/app/voice-changer-audio-effects/id1469967561) · [Google Play](https://play.google.com/store/apps/details?id=studio.onepixel.voicechanger)",
              "- Voice changer with effects（Baviux）有官方宣传片。Google Play 的 6.95 秒预览文件只有视频轨，"
              "从 YouTube 静态取完整音轨时平台要求登录验证。未取得可复核的同名音效。"
              "[Baviux](https://baviux.com/app/voice-changer-with-effects/) · [Google Play 预览文件](https://play-games.googleusercontent.com/vp/mp4/1280x720/qyxSauYAUbo.mp4) · [官方视频 2024](https://www.youtube.com/watch?v=qyxSauYAUbo) · [官方视频 2025](https://www.youtube.com/watch?v=jH1l_QK3GDA)", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(sample_dir, out, names_file, cache):
    import av
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download

    samples = read_json(sample_dir / "samples.json")
    renders = read_json(out / "renders.json")
    names = read_json(names_file)
    sample_map = {sample["id"]: sample for sample in samples}
    expected = {(preset["id"], key) for preset in renders["presets"] for key in sample_map}
    jobs = Counter((row["effect"], row["sample"]) for row in renders["renders"])
    if len(expected) != 156 or expected != jobs.keys() or any(count != 1 for count in jobs.values()):
        raise ValueError("渲染清单须恰好覆盖 52 × 3 个唯一组合")
    models, revisions = {}, {}
    for name, repo in MODELS.items():
        print(f"加载 {name}", flush=True)
        snapshot = Path(snapshot_download(repo, cache_dir=cache,
                                          allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.*"]))
        models[name] = WhisperModel(str(snapshot), device="cpu", compute_type="int8", cpu_threads=4)
        revisions[name] = snapshot.name
    original = {}
    for key, sample in sample_map.items():
        original[key] = measure(sample_dir / sample["file"], sample["reference"], models)
    by_effect = defaultdict(list)
    for index, row in enumerate(renders["renders"], 1):
        by_effect[row["effect"]].append(row)
        if not row.get("error"):
            try:
                path = out / row["file"]
                row["metrics"] = measure(path, sample_map[row["sample"]]["reference"], models)
                compare(row, original[row["sample"]])
                row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            except (av.FFmpegError, OSError, ValueError, RuntimeError) as error:
                row.pop("metrics", None)
                row["error"] = str(error)
        if index % 12 == 0 or row.get("error"):
            print(f"测量 {index}/{len(jobs)} {row['effect']}/{row['sample']} {row.get('error', '')}", flush=True)
    effects = []
    for preset in renders["presets"]:
        clips = by_effect[preset["id"]]
        row = aggregate(preset, clips)
        row["advice"] = tuning(row, clips)
        effects.append(row)
    run_id = os.getenv("GITHUB_RUN_ID")
    results = dict(system=platform.platform(), source=original, samples=samples, effects=effects,
                   clips=renders["renders"], models=revisions,
                   versions={name: version(name) for name in ("faster-whisper", "av", "numpy", "scipy", "praat-parselmouth", "pyloudnorm")},
                   run_url=f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}" if run_id else None)
    (out / "metrics.json").write_text(json.dumps(results, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(out / "report.md", results, names)
    return all(row["valid"] == 3 for row in effects)


def review_timing(out, names_file, headers_file=None):
    path = out / "metrics.json"
    results = read_json(path)
    for source in results["source"].values():
        source.setdefault("playback_frames", source["frames"])
        source.setdefault("timing_basis", "decoded PCM")
    headers = read_json(headers_file) if headers_file else None
    if headers is None:
        import av
    elif set(headers) != {row["file"] for row in results["clips"] if "metrics" in row}:
        raise ValueError("AAC 文件头清单与渲染清单不一致")
    grouped = defaultdict(list)
    for row in results["clips"]:
        grouped[row["effect"]].append(row)
        if "metrics" not in row:
            continue
        metrics = row["metrics"]
        if headers is None:
            export = out / row["file"]
            if hashlib.sha256(export.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"AAC 校验失败：{row['file']}")
            with av.open(str(export)) as container:
                timing = playback_timing(container.streams.audio[0], container.metadata, metrics["decoded_frames"])
        else:
            header = headers[row["file"]]
            if header["container_frames"] != metrics.get("container_frames", metrics.get("declared_frames")):
                raise ValueError(f"AAC 容器帧数复核失败：{row['file']}")
            timing = checked_aac_timing(header["aac_priming_frames"], header["aac_padding_frames"],
                                        header["playback_frames"], header["container_frames"], metrics["decoded_frames"])
        metrics.update(timing)
        compare(row, results["source"][row["sample"]])
    effects = []
    for old in results["effects"]:
        preset = old["preset"]
        rows = grouped[preset["id"]]
        new = aggregate(preset, rows)
        new["advice"] = tuning(new, rows)
        effects.append(new)
    results["effects"] = effects
    results["timing_review"] = "AAC iTunSMPB verified against container and original decode frames"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_report(out / "report.md", results, read_json(names_file))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--names", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--review-timing", action="store_true", help="recheck gapless AAC timing in an existing result")
    parser.add_argument("--timing-headers", type=Path, help="verified AAC headers from the original artifact")
    args = parser.parse_args()
    if args.review_timing:
        review_timing(args.out, args.names, args.timing_headers)
    elif args.samples is None or args.cache is None:
        parser.error("--samples and --cache are required when measuring exports")
    elif not run(args.samples, args.out, args.names, args.cache):
        raise SystemExit("有组合未完成渲染或测量，已保留报告和错误证据")
