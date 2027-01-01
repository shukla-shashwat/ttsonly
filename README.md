# Pokka 1.1 Studio (Hindi & Multilingual TTS + Voice Cloning)

Minimal, CPU-only, **zero-PyTorch** Streamlit app powered exclusively by **Pokka 1.1** (`Apache 2.0` / `CC BY 4.0` voices, pure Rust CPU runtime):

| Model | Params | Disk | Languages / Voices | Standalone RSS | Speed (CPU) |
|---|---|---|---|---|---|
| **Pokka 1.1 Flagship (`pokka-q8`)** | 421M | 474 MB | 25 languages · 40 voices | ~553 MB | 0.35–0.38 RTF |
| **Pokka 1.1 Mini (`pokka-mini-q8`)** | 120M | 154 MB | 15 languages · 30 voices | ~198 MB | 0.12–0.14 RTF (7–8× real-time) |

## Features
- **Zero-Shot Voice Cloning** — upload 5–30s of WAV/FLAC/MP3/OGG/M4A audio, **record directly from your microphone**, or load a saved `.npy` voice profile (~6.5 KB). Reuse cloned voices directly in **Generate Speech**.
- **Exact Pauses** — write `[pause 5s]` anywhere in your script, or adjust the **Pause between paragraphs (seconds)** slider.
- **Strict `LRU=1` Memory Safety** — never holds both models in RAM at once, fitting safely inside **Streamlit Community Cloud** (`690 MB – 2.7 GB RAM`).
- **Lazy Auto-Download** — on Streamlit Cloud, only the selected model downloads on first use.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open **http://localhost:8501**.

## Deploy to Streamlit Community Cloud

1. Push this repo to GitHub (`.gitignore` already excludes `models/` and `*.npy`).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repo & branch, set **Main file path** to `streamlit_app.py`, and click **Deploy**.
   - `requirements.txt` and `packages.txt` (`libsndfile1`, `ffmpeg`) are detected automatically.
