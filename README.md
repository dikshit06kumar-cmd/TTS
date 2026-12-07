# Qwen3-TTS Voice Cloning Web App

A simple single-file Gradio web app for zero-shot voice cloning using [`Qwen/Qwen3-TTS-12Hz-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) from [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS).

- Runs on a free **Google Colab T4 GPU** (no API key, no paid service, no signup)
- Builds and caches the voice clone prompt once per `(ref_audio, ref_text)` pair
- Splits long English text into chunks of up to 3 sentences and joins the generated audio
- Saves all generated `.wav` files to `/content/outputs/`

## Run in Google Colab

1. **Open in Colab, set Runtime to T4 GPU**
   - Upload `app.py` and `requirements.txt` to your Colab session (or clone this repo in Colab).
   - Go to **Runtime → Change runtime type → Hardware accelerator → T4 GPU**.
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the app**
   ```bash
   python app.py
   ```
4. **Open the Gradio link**
   - Wait for the model to download and load, then click the public `https://....gradio.live` URL printed in the output.
   - Upload a 3–10 second WAV or MP3 clip of your voice, enter the exact transcript in `ref_text`, enter your target English text, click **Generate**, listen in the player, and click **Download WAV** to save the file.
