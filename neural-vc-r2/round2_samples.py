"""第二轮固定录音、文本和独立于登记片段的目标评估音。"""

from dataclasses import dataclass
from hashlib import sha256
import io
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
import soundfile as sf

from benchmark import Clip, DATASET, fetch, resample


CREMA = "1658cd342dff90010aa843eaeebd53610a08b1dc"
OCEAN = "613968e3b0b789fc33936fb5eba1973176ba7d11"
RAIN_SHA256 = "c34d12243125c28f09426c076019f8321b602347a8564c38be771cb997c1a152"
IDS = {
    "61": ("source_m", "成人男声（源）"),
    "121": ("source_f", "成人女声（源）"),
    "260": ("adult_m", "成人男声"),
    "237": ("adult_f", "成人女声"),
    "672": ("adult_m2", "另一成人男声"),
    "1221": ("noisy_f", "成人女声（参考音叠加雨声）"),
}


@dataclass
class Fixture:
    id: str
    role: str
    category: str
    ref: Clip
    heldout: Clip
    ref_ids: list
    heldout_ids: list
    transcript: str
    provenance: dict

    def metadata(self):
        return {
            "id": self.id, "role": self.role, "category": self.category,
            "reference_ids": self.ref_ids, "heldout_ids": self.heldout_ids,
            "reference_seconds": len(self.ref.audio) / self.ref.rate,
            "heldout_seconds": len(self.heldout.audio) / self.heldout.rate,
            "heldout_transcript": self.transcript, **self.provenance,
        }


def load_librispeech(cache):
    path = fetch(DATASET, cache / "test-clean.tar.gz", "32fa31d27d2e1cad72775fee3f4849a9", "md5")
    clips = {key: [] for key in IDS}
    transcripts, metadata = {}, {}
    with tarfile.open(path, "r|gz") as archive:
        for entry in archive:
            if not entry.isfile():
                continue
            name = PurePosixPath(entry.name)
            if name.name == "SPEAKERS.TXT":
                for line in archive.extractfile(entry).read().decode("utf-8-sig").splitlines():
                    if line.strip() and not line.lstrip().startswith(";"):
                        sid, sex, _, _, reader = [item.strip() for item in line.split("|", 4)]
                        if sid in IDS:
                            metadata[sid] = (sex, reader)
            elif len(name.parts) == 5 and name.parts[2] in IDS:
                if name.name.endswith(".trans.txt"):
                    for line in archive.extractfile(entry).read().decode().splitlines():
                        key, value = line.split(" ", 1)
                        transcripts[key] = value
                elif name.suffix == ".flac":
                    audio, sr = sf.read(io.BytesIO(archive.extractfile(entry).read()), dtype="float32")
                    if 3 <= audio.size / sr <= 13:
                        clips[name.parts[2]].append(Clip(name.stem, name.parts[3], audio, sr))
    result = []
    for sid, (label, category) in IDS.items():
        source = label.startswith("source_")
        samples = sorted(clips[sid], key=lambda clip: clip.id)
        duration = lambda clip: len(clip.audio) / clip.rate
        heldout = min((clip for clip in samples if duration(clip) <= 10),
                      key=lambda clip: abs(duration(clip) - (10 if source else 8)))
        references = [clip for clip in samples if clip.chapter != heldout.chapter]
        if not references:
            references = [clip for clip in samples if clip.id != heldout.id]
        ref = min(references, key=lambda clip: abs(duration(clip) - 9))
        sex, reader = metadata[sid]
        provenance = {"dataset": "LibriSpeech test-clean", "license": "CC BY 4.0",
                      "dataset_url": "https://www.openslr.org/12", "reader_credit": reader,
                      "dataset_speaker": sid, "sex": sex,
                      "reference_chapter": ref.chapter, "heldout_chapter": heldout.chapter}
        if label == "noisy_f":
            rain_bytes = Path(__file__).with_name("rain.ogg").read_bytes()
            if sha256(rain_bytes).hexdigest() != RAIN_SHA256:
                raise ValueError("Rain.ogg SHA-256 与公有领域原件不匹配")
            rain, rain_rate = sf.read(io.BytesIO(rain_bytes), dtype="float32", always_2d=True)
            noise = resample(rain.mean(axis=1), rain_rate, ref.rate)
            noise = np.resize(noise - noise.mean(), ref.audio.size)
            snr = 10
            ratio = np.linalg.norm(ref.audio) / max(1e-8, np.linalg.norm(noise)) * 10 ** (-snr / 20)
            mixed = ref.audio + noise * ratio
            mixed *= min(1., .95 / max(1e-8, np.max(np.abs(mixed))))
            ref = Clip(ref.id, ref.chapter, mixed.astype(np.float32), ref.rate)
            provenance.update({"reference_snr_db": snr, "noise_credit": "Rain.ogg / ジダネ",
                               "noise_license": "公有领域", "noise_sha256": RAIN_SHA256,
                               "noise_url": "https://commons.wikimedia.org/wiki/File:Rain.ogg"})
        raw_seconds = duration(heldout)
        if source:
            heldout = Clip(heldout.id, heldout.chapter,
                           np.pad(heldout.audio, (0, 10 * heldout.rate - len(heldout.audio))), heldout.rate)
            provenance["heldout_before_padding_seconds"] = raw_seconds
        result.append(Fixture(label, "source" if source else "target", category, ref, heldout,
                              [ref.id], [heldout.id], transcripts[heldout.id], provenance))
    return result


def assemble(cache, label, base, names):
    arrays = []
    for name in names:
        audio, rate = sf.read(fetch(f"{base}/{name}", cache / label / name), dtype="float32")
        audio = resample(audio, rate, 16000)
        peak = max(1e-8, np.max(np.abs(audio)))
        indices = np.flatnonzero(np.abs(audio) >= .015 * peak)
        if len(indices):
            audio = audio[max(0, indices[0] - 480):indices[-1] + 481]
        arrays.extend((audio, np.zeros(1920, np.float32)))
    return Clip("+".join(names), label, np.concatenate(arrays[:-1]), 16000)


def select_fixtures(cache):
    samples = load_librispeech(cache)
    datasets = [
        ("elder", "老人（74 岁男性）",
         f"https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/{CREMA}/AudioWAV",
         ["1034_ITS_NEU_XX.wav", "1034_TIE_NEU_XX.wav", "1034_IOM_NEU_XX.wav"],
         ["1034_MTI_NEU_XX.wav", "1034_IWW_NEU_XX.wav", "1034_ITH_NEU_XX.wav"],
         {"dataset": "CREMA-D", "dataset_url": "https://github.com/CheyneyComputerScience/CREMA-D",
          "license": "ODbL 1.0 / DbCL 1.0", "dataset_speaker": "1034", "age": 74, "sex": "M"}),
        ("child", "小孩（6 岁男孩）",
         f"https://raw.githubusercontent.com/jimbozhang/speechocean762/{OCEAN}/WAVE/SPEAKER0003",
         ["000030012.WAV", "000030024.WAV", "000030040.WAV"],
         ["000030047.WAV", "000030049.WAV", "000030059.WAV"],
         {"dataset": "speechocean762", "dataset_url": "https://www.openslr.org/101",
          "license": "CC BY 4.0", "dataset_speaker": "0003", "age": 6, "sex": "M",
          "note": "母语普通话，英语录音"}),
    ]
    for label, category, base, ref_ids, heldout_ids, provenance in datasets:
        samples.append(Fixture(label, "target", category, assemble(cache, label, base, ref_ids),
                               assemble(cache, label, base, heldout_ids), ref_ids, heldout_ids,
                               "", provenance))
    return samples
