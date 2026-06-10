import os
import soundfile as sf
from kokoro import KPipeline

# Create a directory to store the audio sweeps
output_dir = "output_voices"
os.makedirs(output_dir, exist_ok=True)

# Filtered configuration targeting only American, British, and Mandarin
voice_manifest = {
    "a": {  # American English
        "text": "The colors of the sky fade with the setting sun as the stars begin to shine through the clear night.",
        "voices": [
            "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", 
            "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
            "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", 
            "am_michael", "am_onyx", "am_puck", "am_santa"
        ]
    },
    "b": {  # British English
        "text": "The colors of the sky fade with the setting sun as the stars begin to shine through the clear night.",
        "voices": [
            "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
            "bm_daniel", "bm_fable", "bm_george", "bm_lewis"
        ]
    },
    "z": {  # Mandarin Chinese
        "text": "落日余晖中，天空的色彩渐渐褪去，繁星开始在清澈的的夜空中闪烁。",
        "voices": [
            "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi",
            "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang"
        ]
    }
}

print("🚀 Initializing selective Kokoro voice test sweep...")

for lang_code, data in voice_manifest.items():
    print(f"\n📦 Loading pipeline for language code: '{lang_code}'...")
    try:
        pipeline = KPipeline(lang_code=lang_code)
    except Exception as e:
        print(f"❌ Failed to load pipeline for '{lang_code}': {e}. Skipping.")
        continue

    for voice in data["voices"]:
        output_file = os.path.join(output_dir, f"{voice}.wav")
        print(f" 🎙️  Generating: {voice} -> {output_file}")
        
        try:
            # Generate the audio samples
            generator = pipeline(data["text"], voice=voice, speed=1.0)
            
            for i, (gs, ps, audio) in enumerate(generator):
                # Save the raw audio array natively at 24000 Hz
                sf.write(output_file, audio, 24000)
                break  # Process only the first block for evaluation
        except Exception as e:
            print(f"      ⚠️ Error processing {voice}: {e}")

print(f"\n🎉 Finished! You can find the test waves inside the './{output_dir}' directory.")
