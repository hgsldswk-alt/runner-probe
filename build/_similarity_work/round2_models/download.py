"""Fetch pinned public checkpoint files over HTTPS for the offline benchmark."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil
import sys
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
MODELS = {
    "ChatterboxVC": ("ResembleAI/chatterbox", "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18", {
        "s3gen.safetensors": 1056484620,
    }),
    "FocalCodec50": ("lucadellalib/focalcodec_50hz", "d6d6d9524e52155c85193c2c3b8da1cf8842f019", {
        "model.safetensors": 568554604,
        "config.json": 1534,
    }),
    "CosyVoice3": ("FunAudioLLM/Fun-CosyVoice3-0.5B-2512", "29e01c4e8d000f4bcd70751be16fa94bf3d85a18", {
        "flow.pt": 1329116148,
        "hift.pt": 83202622,
        "campplus.onnx": 28303423,
        "speech_tokenizer_v3.onnx": 969451503,
        "cosyvoice3.yaml": 6934,
    }),
    "GenVC": ("ZexinCai/GenVC", "db1010c1d327f766093e794d30ea0ca181ab8768", {
        "pre_trained/GenVC_large.pth": 3102944876,
        "pre_trained/contentVec.pt": 1330114945,
    }),
    "MeanVC": ("ASLP-lab/MeanVC", "2e2a116d1b1fdd0957c730be5cef3cd2ddf16779", {
        "model_200ms.safetensors": 56271424,
        "vocos.pt": 33223980,
        "fastu2++.pt": 91972768,
    }),
    "MeanVC2": ("ASLP-lab/MeanVC2", "39cdd19522fe896c227da691314d9a0e3b995486", {
        "meanvc2_120ms_40ms.safetensors": 70839448,
        "vocos.pt": 33223674,
        "fastu2pp_160ms.pt": 246275643,
    }),
}


def fetch(repo, revision, name, size, path):
    if path.exists() and path.stat().st_size == size:
        return path.name
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{quote(name)}?download=true"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    for attempt in range(5):
        try:
            request = Request(url, headers={"User-Agent": "Python-Audio-Benchmark"})
            with urlopen(request, timeout=28) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=2**20)
            if temporary.stat().st_size != size:
                raise ValueError(f"expected {size} bytes, got {temporary.stat().st_size}")
            temporary.replace(path)
            return path.name
        except (URLError, OSError, ValueError) as error:
            print(f"{name}, attempt {attempt + 1}: {error!r}", flush=True)
    raise RuntimeError(f"Download failed: {url}")


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = []
        for model in sys.argv[1:] or MODELS:
            repo, revision, files = MODELS[model]
            jobs.extend(pool.submit(fetch, repo, revision, name, size, ROOT / model / name)
                        for name, size in files.items())
        for result in as_completed(jobs):
            print(result.result(), flush=True)
