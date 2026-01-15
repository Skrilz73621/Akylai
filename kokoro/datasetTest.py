from kokoro import KPipeline
import soundfile as sf
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
import os
import torch

# -----------------------
# Setup
# -----------------------
AUDIO_DIR = "audio"
SAMPLE_RATE = 24000
VOICE = "af_heart"
LANG = "a"

os.makedirs(AUDIO_DIR, exist_ok=True)

pipeline = KPipeline(lang_code=LANG)

ds = load_dataset("nineninesix/harvard-sentences-tts-benchmark-kani-result")
dataset = ds["train"]

# 🔥 ВАЖНО: убираем audio-колонку
dataset = dataset.remove_columns(
    [col for col in dataset.column_names if col != "text"]
)

# -----------------------
# Generation loop
# -----------------------
for i, sample in enumerate(tqdm(dataset)):
    uid = f"{i:06d}"
    out_path = os.path.join(AUDIO_DIR, f"{uid}.wav")

    if os.path.exists(out_path):
        continue

    text = sample.get("text", "").strip()
    if not text:
        continue

    try:
        generator = pipeline(
            text,
            voice=VOICE,
            speed=1.0,
            split_pattern=r"\n+"
        )

        chunks = []
        for _, _, audio in generator:
            chunks.append(audio)

        if not chunks:
            continue

        full_audio = np.concatenate(chunks)
        sf.write(out_path, full_audio, SAMPLE_RATE)

    except Exception as e:
        print(f"[ERROR] sample {i}: {e}")

    torch.cuda.empty_cache()

print("✅ Готово: все тексты озвучены")
