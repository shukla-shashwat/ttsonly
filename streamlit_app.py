"""Pokka 1.1 Studio — Hindi & Multilingual TTS with Zero-Shot Voice Cloning.

Ships ONLY the two Pokka 1.1 Q8 models (Apache 2.0, pure Rust CPU runtime, zero PyTorch):
  - Pokka 1.1 Flagship (421M Q8 — Voice Cloning)  [~474 MB disk, ~553 MB standalone RSS]
  - Pokka 1.1 Mini (120M Q8 — Voice Cloning)      [~154 MB disk, ~198 MB standalone RSS]

Built for Streamlit Community Cloud (690 MB - 2.7 GB RAM, CPU-only).
Supports:
  - Zero-shot voice cloning from WAV/FLAC/MP3/OGG/M4A upload, browser mic, or saved .npy profile
  - Exact pause markers like [pause 5s] and automatic pause between blank-line paragraphs
  - Strict LRU=1 model loading so both models are never held in RAM simultaneously
"""

from __future__ import annotations

import gc
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from download_models import MODELS_DIR, download_pokka, is_model_ready

st.set_page_config(
    page_title="Pokka 1.1 Studio — Voice Cloning & Hindi TTS",
    page_icon="🎙️",
    layout="centered",
)

MODELS: dict[str, dict[str, Any]] = {
    "pokka-q8": {
        "label": "Pokka 1.1 Flagship (421M Q8 — Voice Cloning)",
        "size_mb": 474,
        "rss_est": "~553 MB",
        "langs": ["hi", "en", "bn", "ur", "ar", "cs", "de", "es", "fa", "fr", "id", "it", "ja", "ko", "nl", "pl", "pt", "ru", "sv", "th", "tr", "uk", "vi", "yue", "zh"],
    },
    "pokka-mini-q8": {
        "label": "Pokka 1.1 Mini (120M Q8 — Voice Cloning)",
        "size_mb": 154,
        "rss_est": "~198 MB",
        "langs": ["hi", "en", "ar", "cs", "de", "es", "fa", "fr", "it", "ja", "ko", "pt", "ru", "uk", "zh"],
    },
}

LANG_NAMES = {
    "hi": "Hindi (hi)", "en": "English (en)", "bn": "Bengali (bn)", "ur": "Urdu (ur)",
    "ar": "Arabic (ar)", "cs": "Czech (cs)", "de": "German (de)", "es": "Spanish (es)",
    "fa": "Persian (fa)", "fr": "French (fr)", "id": "Indonesian (id)", "it": "Italian (it)",
    "ja": "Japanese (ja)", "ko": "Korean (ko)", "nl": "Dutch (nl)", "pl": "Polish (pl)",
    "pt": "Portuguese (pt)", "ru": "Russian (ru)", "sv": "Swedish (sv)", "th": "Thai (th)",
    "tr": "Turkish (tr)", "uk": "Ukrainian (uk)", "vi": "Vietnamese (vi)",
    "yue": "Cantonese (yue)", "zh": "Mandarin (zh)",
}

_PAUSE_RE = re.compile(r"\[pause\s+(\d+(?:\.\d+)?)\s*s?\]", flags=re.IGNORECASE)
_PARA_RE = re.compile(r"\n\s*\n+")


@st.cache_resource
def _runtime_state() -> dict[str, Any]:
    return {"lock": threading.Lock(), "variant": None, "tts": None}


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 1)


def _get_tts(variant: str):
    state = _runtime_state()
    if state["variant"] == variant and state["tts"] is not None:
        return state["tts"]

    if not is_model_ready(variant):
        bar = st.progress(0.0, text=f"Downloading {MODELS[variant]['label']} (first run only)...")
        download_pokka(
            variant,
            progress_cb=lambda frac, name: bar.progress(frac, text=f"Downloading {name} ({int(frac * 100)}%)"),
        )
        bar.empty()

    # Unload the other variant first to keep peak RAM low (strict LRU=1)
    if state["tts"] is not None:
        state["tts"] = None
        state["variant"] = None
        gc.collect()

    from pokka import PokkaTTS
    tts = PokkaTTS.from_pretrained(str(MODELS_DIR / variant), backend="cpu")
    state["tts"] = tts
    state["variant"] = variant
    return tts


def _float_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    arr = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _parse_segments(text: str, paragraph_pause_s: float) -> list[tuple[str, Any]]:
    """Split text into ('text', str) and ('pause', float_seconds) segments."""
    segments: list[tuple[str, Any]] = []
    paragraphs = [p.strip() for p in _PARA_RE.split(text.strip()) if p.strip()]
    for p_idx, para in enumerate(paragraphs):
        if p_idx > 0 and paragraph_pause_s > 0:
            segments.append(("pause", float(paragraph_pause_s)))
        parts = _PAUSE_RE.split(para)
        for i, part in enumerate(parts):
            if i % 2 == 1:
                sec = max(0.0, min(30.0, float(part)))
                if sec > 0:
                    segments.append(("pause", sec))
            elif part.strip():
                segments.append(("text", part.strip()))
    return segments


def _synthesize_with_pauses(
    tts,
    text: str,
    lang: str,
    voice: Any,
    temp: float,
    paragraph_pause_s: float,
) -> tuple[bytes, int]:
    sr = int(tts.SAMPLE_RATE)
    segments = _parse_segments(text, paragraph_pause_s)
    pieces: list[np.ndarray] = []
    for kind, val in segments:
        if kind == "pause":
            pieces.append(np.zeros(int(round(val * sr)), dtype=np.float32))
        else:
            wav, _info = tts.generate(val, lang=lang, voice=voice, temp=temp)
            pieces.append(np.asarray(wav, dtype=np.float32).reshape(-1))
    full = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    return _float_to_wav_bytes(full, sr), sr


def _convert_to_wav_if_needed(src_path: str) -> tuple[str, bool]:
    """Convert .m4a / unsupported formats to WAV using ffmpeg if available."""
    ext = Path(src_path).suffix.lower()
    if ext in (".wav", ".flac", ".ogg", ".mp3"):
        return src_path, False
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(f"Unsupported format '{ext}'. Please upload WAV, FLAC, MP3, or OGG (or install ffmpeg).")
    out_fd, out_path = tempfile.mkstemp(suffix=".wav")
    os.close(out_fd)
    subprocess.run(
        [ffmpeg, "-y", "-i", src_path, "-ac", "1", "-ar", "24000", out_path],
        check=True,
        capture_output=True,
        timeout=30,
    )
    return out_path, True


def _ordered_voices(tts) -> list[tuple[str, str]]:
    """Return [(voice_id, display_label)] with Hindi voices pinned first."""
    all_ids = list(tts.list_voices())
    priority = [v for v in ("hi", "hi-m", "bn", "ur", "en-us-f", "en-gb-m2", "en-intl-f") if v in all_ids]
    ordered = priority + [v for v in all_ids if v not in priority]
    out: list[tuple[str, str]] = []
    for vid in ordered:
        try:
            info = tts.voice_info(vid)
            label = f"{info.get('name', vid)} (`{vid}`)"
        except Exception:
            label = vid
        out.append((vid, label))
    return out


if "history" not in st.session_state:
    st.session_state.history = []
if "saved_voices" not in st.session_state:
    # {name: np.ndarray}
    st.session_state.saved_voices = {}

# Sidebar — Model selection & RAM monitor
with st.sidebar:
    st.subheader("Model")
    variant = st.radio(
        "Choose Pokka 1.1 model",
        options=list(MODELS.keys()),
        format_func=lambda k: MODELS[k]["label"],
        index=0,
    )
    meta = MODELS[variant]
    status_tag = "Local ready" if is_model_ready(variant) else f"Downloads {meta['size_mb']} MB on first run"
    st.caption(f"Disk: **{meta['size_mb']} MB** · Est. RSS: **{meta['rss_est']}** · {status_tag}")

    st.divider()
    st.subheader("System RAM")
    ram_slot = st.empty()

    def _refresh_ram():
        rss = _rss_mb()
        with ram_slot.container():
            st.metric("Process RAM (RSS)", f"{rss:.1f} MB")
            st.progress(min(1.0, rss / 2700.0), text=f"{rss:.0f} MB / 2.7 GB max (690 MB floor)")

    _refresh_ram()

    if st.session_state.saved_voices:
        st.divider()
        st.subheader("Saved Cloned Voices")
        for vname in list(st.session_state.saved_voices.keys()):
            st.write(f"• {vname}")

    st.divider()
    st.caption(
        "**Pause tips:**\n"
        "- Type `[pause 5s]` anywhere in your text for an exact 5-second pause.\n"
        "- Leave a blank line between paragraphs to insert the Paragraph Pause slider duration."
    )

st.title("🎙️ Pokka 1.1 Studio")
st.caption("Hindi & Multilingual Neural TTS with Zero-Shot Voice Cloning · Pure Rust CPU Runtime (Apache 2.0)")

tab_tts, tab_clone = st.tabs(["🎙️ Generate Speech", "🧬 Clone Voice"])

with tab_clone:
    st.write(
        "Clone any voice from **5–30 seconds** of clean speech — **no training and no transcript needed**. "
        "Your saved voice profile is only **~6.5 KB** (`.npy`) and can be reused directly in **Generate Speech**."
    )
    src_mode = st.radio("Reference source", ["Upload audio / .npy", "Record with microphone"], horizontal=True)
    ref_bytes: bytes | None = None
    ref_name = "ref.wav"

    if src_mode == "Upload audio / .npy":
        up = st.file_uploader(
            "Upload reference voice (WAV, FLAC, MP3, OGG, M4A) or saved .npy profile",
            type=["wav", "flac", "mp3", "ogg", "m4a", "npy"],
        )
        if up is not None:
            ref_bytes = up.getvalue()
            ref_name = up.name
    else:
        rec = st.audio_input("Record 5–15 seconds of clear speech in a quiet room")
        if rec is not None:
            ref_bytes = rec.getvalue()
            ref_name = "mic_recording.wav"

    voice_name = st.text_input("Name for this cloned voice", value="My Cloned Voice")
    cc1, cc2 = st.columns(2)
    with cc1:
        clone_lang = st.selectbox(
            "Preview language",
            options=meta["langs"],
            format_func=lambda c: LANG_NAMES.get(c, c),
            index=0,
            key="clone_lang",
        )
    with cc2:
        clone_temp = st.slider("Variation (temp)", 0.10, 0.80, 0.25, 0.05, key="clone_temp")

    clone_text = st.text_area(
        "Test text (supports [pause 5s])",
        value="नमस्ते! अब यह मेरी क्लोन की हुई आवाज़ में हिंदी बोल रहा है। [pause 2s] आप इसे किसी भी भाषा में सुन सकते हैं।",
        height=105,
        key="clone_text",
    )

    bc1, bc2 = st.columns(2)
    do_clone_save = bc1.button("Save Cloned Voice Profile", disabled=ref_bytes is None, use_container_width=True)
    do_clone_speak = bc2.button("Clone & Generate Preview", type="primary", disabled=ref_bytes is None, use_container_width=True)

    if (do_clone_save or do_clone_speak) and ref_bytes is not None:
        suffix = Path(ref_name).suffix.lower() or ".wav"
        tmp_src = None
        tmp_wav = None
        created_tmp_wav = False
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tf.write(ref_bytes)
                tmp_src = tf.name
            with st.spinner("Loading model & encoding voice..."):
                state = _runtime_state()
                with state["lock"]:
                    tts = _get_tts(variant)
                    if suffix == ".npy":
                        emb = np.load(tmp_src)
                    else:
                        tmp_wav, created_tmp_wav = _convert_to_wav_if_needed(tmp_src)
                        emb = tts.encode_voice(tmp_wav)
                    clean_name = (voice_name or "My Cloned Voice").strip()
                    st.session_state.saved_voices[clean_name] = emb

                    preview_bytes = None
                    sr = int(tts.SAMPLE_RATE)
                    elapsed = 0.0
                    if do_clone_speak and clone_text.strip():
                        t0 = time.perf_counter()
                        preview_bytes, sr = _synthesize_with_pauses(
                            tts, clone_text, clone_lang, emb, temp=clone_temp, paragraph_pause_s=1.0
                        )
                        elapsed = time.perf_counter() - t0
            _refresh_ram()
            st.success(f"Saved cloned voice **{clean_name}**! You can now select it in the **Generate Speech** tab too.")

            npy_buf = io.BytesIO()
            np.save(npy_buf, emb)
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Download Voice Profile (.npy)",
                data=npy_buf.getvalue(),
                file_name=f"{re.sub(r'[^a-zA-Z0-9_-]+', '_', clean_name).strip('_') or 'voice'}.npy",
                mime="application/octet-stream",
                use_container_width=True,
            )
            if preview_bytes is not None:
                dur = max(0.0, (len(preview_bytes) - 44) / (2.0 * sr))
                st.audio(preview_bytes, format="audio/wav")
                st.caption(f"Preview: `{elapsed:.2f}s` gen · `{dur:.2f}s` audio · RTF `{elapsed / max(dur, 1e-6):.2f}` · `24 kHz`")
                dl2.download_button(
                    "Download Preview WAV",
                    data=preview_bytes,
                    file_name="cloned_preview.wav",
                    mime="audio/wav",
                    use_container_width=True,
                )
        except Exception as exc:
            st.error(f"Cloning failed: {exc}")
        finally:
            if tmp_src and os.path.exists(tmp_src):
                os.unlink(tmp_src)
            if created_tmp_wav and tmp_wav and os.path.exists(tmp_wav):
                os.unlink(tmp_wav)
    st.caption("Only clone a voice with the speaker's permission.")

with tab_tts:
    # Build built-in + cloned voice list without forcing a slow model load if not ready
    cloned_choices = [(f"cloned:{name}", f"🧬 {name} (Cloned)") for name in st.session_state.saved_voices]
    builtin_choices = [
        ("hi", "Hindi — Female (SYSPIN) (hi)"),
        ("hi-m", "Hindi — Male (SYSPIN) (hi-m)"),
        ("en-us-f", "English US — Female (en-us-f)"),
        ("en-gb-m2", "English UK — Male 2 (en-gb-m2)"),
        ("en-intl-f", "English Intl — Female (en-intl-f)"),
    ]
    if variant == "pokka-q8":
        builtin_choices.extend([
            ("bn", "Bengali — Female (bn)"),
            ("ur", "Urdu — Female (ur)"),
        ])
    # If model is already loaded in memory, show every built-in voice (40 for Flagship, 30 for Mini)
    _st = _runtime_state()
    if _st["variant"] == variant and _st["tts"] is not None:
        builtin_choices = [(vid, lbl.replace("`", "")) for vid, lbl in _ordered_voices(_st["tts"])]

    voice_choices = cloned_choices + builtin_choices
    voice_map = {k: lbl for k, lbl in voice_choices}

    SAMPLES = {
        "Hindi Greeting": "नमस्ते दोस्तों, राधे कृष्णा। मेरे यूट्यूब चैनल में आप सभी का बहुत-बहुत स्वागत है।",
        "5s Pause Demo": "हेलो दोस्तों, आज हम प्लम केक बनाएंगे।\n[pause 5s]\nसबसे पहले कड़ाही को दस मिनट प्रीहीट कर लें।",
        "Multi-Paragraph": "पहला वाक्य यहाँ है।\n\nदूसरा वाक्य पाँच सेकंड बाद आएगा।",
    }
    if "tts_text" not in st.session_state:
        st.session_state.tts_text = SAMPLES["Hindi Greeting"]

    scols = st.columns(len(SAMPLES))
    for col, (lbl, txt) in zip(scols, SAMPLES.items()):
        if col.button(lbl, use_container_width=True, key=f"s_{lbl}"):
            st.session_state.tts_text = txt

    text = st.text_area(
        "Text to speak (use [pause 5s] for exact pauses)",
        key="tts_text",
        height=130,
        max_chars=5000,
    )

    c1, c2 = st.columns([1.4, 1.0])
    with c1:
        selected_voice_key = st.selectbox(
            "Voice (built-in or your cloned voices)",
            options=[k for k, _ in voice_choices],
            format_func=lambda k: voice_map[k],
            index=0,
        )
    with c2:
        lang = st.selectbox(
            "Language",
            options=meta["langs"],
            format_func=lambda c: LANG_NAMES.get(c, c),
            index=0,
        )

    p1, p2 = st.columns(2)
    with p1:
        paragraph_pause_s = st.slider(
            "Pause between paragraphs (seconds)",
            min_value=0.0,
            max_value=10.0,
            value=0.5,
            step=0.5,
            help="Silence added wherever there is a blank line between paragraphs.",
        )
    with p2:
        temp = st.slider(
            "Expressiveness / variation (temp)",
            min_value=0.10,
            max_value=0.80,
            value=0.25,
            step=0.05,
            help="Lower (0.15–0.25) is steadier; higher adds variation.",
        )

    if st.button("Generate Speech", type="primary", use_container_width=True):
        clean_text = text.strip()
        if not clean_text:
            st.warning("Please enter some text first.")
        else:
            with st.spinner(f"Synthesizing with {meta['label']}..."):
                try:
                    state = _runtime_state()
                    with state["lock"]:
                        tts = _get_tts(variant)
                        if selected_voice_key.startswith("cloned:"):
                            v_arg = st.session_state.saved_voices[selected_voice_key[len("cloned:"):]]
                        else:
                            v_arg = selected_voice_key
                        t0 = time.perf_counter()
                        wav_bytes, sr = _synthesize_with_pauses(
                            tts, clean_text, lang, v_arg, temp=temp, paragraph_pause_s=paragraph_pause_s
                        )
                        elapsed = time.perf_counter() - t0
                    err = None
                except Exception as exc:
                    err = str(exc)

            if err:
                st.error(f"Error: {err}")
            else:
                dur = max(0.0, (len(wav_bytes) - 44) / (2.0 * sr))
                rtf = elapsed / dur if dur > 0 else 0.0
                _refresh_ram()
                st.audio(wav_bytes, format="audio/wav")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Gen Time", f"{elapsed:.2f}s")
                m2.metric("Duration", f"{dur:.2f}s")
                m3.metric("RTF", f"{rtf:.2f}")
                m4.metric("RAM (RSS)", f"{_rss_mb():.1f} MB")
                st.download_button(
                    "Download WAV",
                    data=wav_bytes,
                    file_name=f"{variant}_{lang}.wav",
                    mime="audio/wav",
                )
                st.session_state.history.insert(0, {
                    "model": meta["label"],
                    "voice": voice_map[selected_voice_key],
                    "lang": lang,
                    "text": clean_text[:180],
                    "wav": wav_bytes,
                    "gen": elapsed,
                    "dur": dur,
                    "rtf": rtf,
                })
                st.session_state.history = st.session_state.history[:8]

    if st.session_state.history:
        st.divider()
        hc1, hc2 = st.columns([4, 1])
        hc1.subheader("Comparison History")
        if hc2.button("Clear", use_container_width=True):
            st.session_state.history = []
            st.rerun()
        for item in st.session_state.history:
            with st.container(border=True):
                st.markdown(
                    f"**{item['model']}** — `{item['voice']}` · `{item['lang']}` · "
                    f"Gen `{item['gen']:.2f}s` · Audio `{item['dur']:.2f}s` · RTF `{item['rtf']:.2f}`"
                )
                st.caption(item["text"])
                st.audio(item["wav"], format="audio/wav")
