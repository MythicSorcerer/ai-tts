import soundfile as sf
from kokoro_mlx import KokoroTTS

# 1. Initialize the pipeline (auto-downloads from mlx-community on first run)
tts = KokoroTTS.from_pretrained()

text = "Running local text to speech on an M4 Mac via MLX is incredibly fast."

# 2. Generate and save the file
# Out of the box, it supports native 24000Hz or upsampled 48000Hz
result = tts.save(text, "output.wav", voice="af_heart", sample_rate=48000)

print(f"Generated {result.duration:.2f} seconds of audio successfully!")
