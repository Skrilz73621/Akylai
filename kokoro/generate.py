from kokoro import KPipeline
import soundfile as sf
import numpy as np
from tqdm import tqdm

pipeline = KPipeline(lang_code="a")

dataset = ds["train"]

for i, sample in enumerate(tqdm(dataset)):
    text = sample["text"]

    generator = pipeline(
        text,
        voice="af_heart",
        speed=1.0,
        split_pattern=r"\n+"
    )

    chunks = []
    for _, _, audio in generator:
        chunks.append(audio)

    if not chunks:
        continue

    full_audio = np.concatenate(chunks)
    sf.write(f"audio/{i:04d}.wav", full_audio, 24000)
