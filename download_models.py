"""Download Pokka 1.1 Flagship (421M Q8) and/or Mini (120M Q8) from Hugging Face."""

from __future__ import annotations

import os
from pathlib import Path
import requests
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
VALID_VARIANTS = ("pokka-q8", "pokka-mini-q8")


def is_model_ready(variant: str) -> bool:
    return (MODELS_DIR / variant / "model.safetensors").exists()


def download_pokka(variant: str, progress_cb=None) -> Path:
    """Download a single Pokka Q8 bundle (pokka-q8 or pokka-mini-q8) into ./models/<variant>/."""
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VALID_VARIANTS}")

    out_dir = MODELS_DIR / variant
    if is_model_ready(variant):
        return out_dir

    prefix = f"{variant}/"
    info = HfApi().repo_info("bgub/pokka", files_metadata=True)
    files = [(s.rfilename, s.size or 0) for s in sorted(info.siblings, key=lambda x: x.rfilename) if s.rfilename.startswith(prefix)]
    total_all = max(1, sum(sz for _, sz in files))
    done_all = 0

    for rpath, sz in files:
        rel = rpath[len(prefix):]
        dest = out_dir / rel
        if dest.exists() and ((sz and dest.stat().st_size == sz) or (not sz and dest.stat().st_size > 0)):
            done_all += sz
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        url = f"https://huggingface.co/bgub/pokka/resolve/main/{rpath}"
        with requests.get(url, stream=True, timeout=120, allow_redirects=True) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 512):
                    if not chunk:
                        continue
                    f.write(chunk)
                    done_all += len(chunk)
                    if progress_cb:
                        progress_cb(min(1.0, done_all / total_all), rel)
        tmp.replace(dest)
    return out_dir


if __name__ == "__main__":
    raw = os.environ.get("POKKA_VARIANTS", "pokka-q8,pokka-mini-q8")
    for v in [x.strip() for x in raw.split(",") if x.strip()]:
        print(f"Downloading {v}...", flush=True)
        p = download_pokka(v)
        print(f"Ready: {p}", flush=True)
