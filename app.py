"""Gradio web app for voice cloning with Qwen/Qwen3-TTS-12Hz-0.6B-Base."""

from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/content/outputs"))
SENTENCES_PER_CHUNK = 3
CHUNK_PAUSE_SECONDS = 0.15

_model: Qwen3TTSModel | None = None
_prompt_cache: dict[tuple[str, str], Any] = {}


def get_model() -> Qwen3TTSModel:
    """Load and cache the Qwen3-TTS 0.6B Base model on CUDA."""
    global _model
    if _model is None:
        _model = Qwen3TTSModel.from_pretrained(
            MODEL_ID,
            device_map="cuda:0",
            dtype=torch.bfloat16,
        )
    return _model


def _file_sha256(path: str) -> str:
    """Return SHA-256 hex digest for a file so identical uploads reuse the prompt."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def get_or_create_voice_prompt(
    model: Qwen3TTSModel, ref_audio: str, ref_text: str
) -> tuple[Any, bool]:
    """Return a cached voice clone prompt or build it once from reference audio and text."""
    normalized_ref_text = ref_text.strip()
    cache_key = (_file_sha256(ref_audio), normalized_ref_text)
    if cache_key in _prompt_cache:
        return _prompt_cache[cache_key], True

    prompt_items = model.create_voice_clone_prompt(
        ref_audio=ref_audio,
        ref_text=normalized_ref_text,
    )
    _prompt_cache[cache_key] = prompt_items
    return prompt_items, False


def split_text_into_chunks(text: str, max_sentences: int = SENTENCES_PER_CHUNK) -> list[str]:
    """Split input text into chunks of up to `max_sentences` sentences."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    # Split after sentence-ending punctuation followed by whitespace (avoiding decimals like 3.14).
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])(?:\"|'|\)|\])?\s+(?=[A-Z0-9\"'(\[])", cleaned)
        if s.strip()
    ]
    if not sentences:
        sentences = [cleaned]

    chunks: list[str] = []
    for i in range(0, len(sentences), max_sentences):
        chunks.append(" ".join(sentences[i : i + max_sentences]))
    return chunks


def join_audio_chunks(
    wav_chunks: list[np.ndarray], sample_rate: int, pause_seconds: float = CHUNK_PAUSE_SECONDS
) -> np.ndarray:
    """Concatenate generated waveform chunks with a short silence between chunks."""
    if not wav_chunks:
        raise ValueError("No audio chunks were generated.")

    normalized = [np.asarray(chunk, dtype=np.float32).squeeze() for chunk in wav_chunks]
    if len(normalized) == 1 or pause_seconds <= 0:
        return np.concatenate(normalized, axis=0)

    silence = np.zeros(int(sample_rate * pause_seconds), dtype=np.float32)
    pieces: list[np.ndarray] = []
    for idx, chunk in enumerate(normalized):
        if idx > 0:
            pieces.append(silence)
        pieces.append(chunk)
    return np.concatenate(pieces, axis=0)


def generate_speech(
    ref_audio: str | None, ref_text: str, target_text: str
) -> tuple[str | None, str | None, str]:
    """Clone the reference voice and synthesize `target_text` into a WAV file."""
    if not ref_audio or not os.path.exists(ref_audio):
        raise gr.Error("Please upload a reference audio file (WAV or MP3, 3-10 seconds).")
    if not ref_text or not ref_text.strip():
        raise gr.Error("Please enter ref_text (the exact words spoken in the reference audio).")
    if not target_text or not target_text.strip():
        raise gr.Error("Please enter the new text to generate.")

    chunks = split_text_into_chunks(target_text, max_sentences=SENTENCES_PER_CHUNK)
    model = get_model()
    prompt_items, reused_prompt = get_or_create_voice_prompt(model, ref_audio, ref_text)

    generated_wavs: list[np.ndarray] = []
    sample_rate: int | None = None

    for chunk in chunks:
        wavs, sr = model.generate_voice_clone(
            text=chunk,
            language="English",
            voice_clone_prompt=prompt_items,
        )
        generated_wavs.append(wavs[0])
        sample_rate = int(sr)

    if sample_rate is None:
        raise gr.Error("Audio generation failed to return a sample rate.")

    combined_audio = join_audio_chunks(generated_wavs, sample_rate)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / f"cloned_{timestamp}.wav"
    sf.write(str(output_path), combined_audio, sample_rate)

    prompt_note = "Reused cached voice clone prompt." if reused_prompt else "Created new voice clone prompt."
    status = (
        f"Generated {len(chunks)} chunk(s) | {prompt_note} | "
        f"Saved to {output_path}"
    )
    return str(output_path), str(output_path), status


def build_ui() -> gr.Blocks:
    """Create the Gradio Blocks interface."""
    with gr.Blocks(title="Qwen3-TTS Voice Cloning") as demo:
        gr.Markdown(
            "# Qwen3-TTS Voice Cloning (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`)\n"
            "Upload a 3-10 second WAV/MP3 sample of your voice, enter the exact words spoken in it, "
            "and generate new English speech."
        )

        with gr.Row():
            with gr.Column():
                ref_audio_input = gr.Audio(
                    label="Reference Audio (WAV/MP3, 3-10 seconds)",
                    type="filepath",
                    sources=["upload", "microphone"],
                )
                ref_text_input = gr.Textbox(
                    label="Reference Text (ref_text)",
                    placeholder="Type the exact words spoken in the reference audio...",
                    lines=3,
                )
                target_text_input = gr.Textbox(
                    label="Text to Generate (English)",
                    placeholder="Enter the new English text to speak in the cloned voice...",
                    lines=6,
                )
                generate_btn = gr.Button("Generate", variant="primary")

            with gr.Column():
                audio_output = gr.Audio(
                    label="Generated Speech",
                    type="filepath",
                    interactive=False,
                )
                download_btn = gr.DownloadButton(
                    label="Download WAV",
                    value=None,
                )
                status_output = gr.Textbox(
                    label="Status",
                    interactive=False,
                )

        generate_btn.click(
            fn=generate_speech,
            inputs=[ref_audio_input, ref_text_input, target_text_input],
            outputs=[audio_output, download_btn, status_output],
        )

    return demo


def main() -> None:
    """Ensure output directory exists, preload the model, and launch Gradio."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    get_model()
    demo = build_ui()
    demo.launch(share=True, server_name="0.0.0.0")


if __name__ == "__main__":
    main()
