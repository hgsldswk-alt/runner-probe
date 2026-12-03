"""Use official CosyVoice3 VC inference modules without loading the TTS LLM."""

from io import StringIO
import logging
from pathlib import Path
import re
import sys
import types

import torch


ROOT = Path(__file__).resolve().parent


def build(weights):
    sys.path[:0] = [str(ROOT / "CosyVoice-main"), str(ROOT / "Matcha-TTS")]
    # Matcha's package initializer eagerly loads the Lightning training stack.
    package = types.ModuleType("matcha.utils")
    package.__path__ = [str(ROOT / "Matcha-TTS/matcha/utils")]
    sys.modules["matcha.utils"] = package
    logger = types.ModuleType("matcha.utils.pylogger")
    logger.get_pylogger = logging.getLogger
    sys.modules["matcha.utils.pylogger"] = logger
    from hyperpyyaml import load_hyperpyyaml
    from cosyvoice.cli.frontend import CosyVoiceFrontEnd
    from cosyvoice.cli.model import CosyVoice3Model
    logging.getLogger("numba").setLevel(logging.WARNING)

    raw = (weights / "cosyvoice3.yaml").read_text(encoding="utf-8")
    waveform = raw.split("hifigan: !new:", 1)[0]
    waveform, count = re.subn(r"(?ms)^llm: !new:.*?(?=^flow: !new:)", "", waveform)
    assert count == 1
    config = load_hyperpyyaml(StringIO(waveform))
    flow, hift = config["flow"], config["hift"]
    flow.load_state_dict(torch.load(weights / "flow.pt", map_location="cpu", weights_only=True, mmap=True))
    decoder = torch.load(weights / "hift.pt", map_location="cpu", weights_only=True, mmap=True)
    hift.load_state_dict({k.removeprefix("generator."): v for k, v in decoder.items()})
    flow.eval()
    hift.eval()
    model = CosyVoice3Model(None, flow, hift)
    frontend = CosyVoiceFrontEnd(lambda: None, config["mel_spec_transform1"],
                                str(weights / "campplus.onnx"), str(weights / "speech_tokenizer_v3.onnx"))

    def convert(source, target):
        arguments = frontend.frontend_vc(str(source), str(target), config["sample_rate"])
        wav = next(model.tts(**arguments, stream=False))["tts_speech"]
        return wav.detach().numpy().ravel(), config["sample_rate"]

    return convert, {name: {"parameters": sum(p.numel() for p in part.parameters())}
                     for name, part in (("flow", flow), ("HiFT", hift))}
