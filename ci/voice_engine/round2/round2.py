import re

from faster_whisper import WhisperModel
import numpy as np
import parselmouth
from resemblyzer import VoiceEncoder
from scipy import signal

from benchmark import cosine, embed, resample, validate_audio
from round2_samples import select_fixtures

RATE = 22050


def loudness(audio, rate):
    import pyloudnorm as pyln

    return float(pyln.Meter(rate).integrated_loudness(audio))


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
