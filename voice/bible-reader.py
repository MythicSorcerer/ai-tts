import os
import re
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
from kokoro_mlx import KokoroTTS

# --- CONFIGURATION ---
BIBLE_FILE = "bible.txt"
OUTPUT_DIR = "bible_audio_chunks"
VOICE = "af_heart"  
SPEED = 1.0        

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Initializing Kokoro TTS...")
tts = KokoroTTS.from_pretrained()

def clean_and_chunk_bible(file_path):
    """
    Robustly parses the bible file line-by-line, strips numbers like 1:1,
    and returns a clean list of text blocks.
    """
    chunks = []
    current_words = []
    
    # Matches patterns like '1:1', '12:100', ' 1:1 '
    verse_pattern = re.compile(r'\b\d+:\d+\b')
    
    if not os.path.exists(file_path):
        print(f"\n❌ Error: Could not find '{file_path}' in this directory.")
        return []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            # Strip verse headers/numbers
            line_cleaned = verse_pattern.sub("", line).strip()
            
            # Skip empty lines or pure blank lines
            if not line_cleaned:
                continue
                
            # Collect words
            current_words.extend(line_cleaned.split())
            
            # Once we accumulate ~150 words (a comfortable structural paragraph), make a chunk
            if len(current_words) >= 150:
                chunks.append(" ".join(current_words))
                current_words = []
                
        # Catch remaining trailing text
        if current_words:
            chunks.append(" ".join(current_words))
            
    return chunks

def synthesize_worker(chunk_index, text, filepath):
    """Background task running on the M4 GPU via MLX."""
    try:
        start_time = time.time()
        # Native 24000Hz processing is crisp and efficient
        tts.save(text, filepath, voice=VOICE, speed=SPEED, sample_rate=24000)
        duration = time.time() - start_time
        return chunk_index, filepath, True, duration
    except Exception as e:
        print(f"\n[Error synthesizing chunk {chunk_index}]: {e}")
        return chunk_index, filepath, False, 0

def main():
    chunks = clean_and_chunk_bible(BIBLE_FILE)
    total_chunks = len(chunks)
    
    if total_chunks == 0:
        print("❌ Chunker processed 0 text segments. Check if your bible.txt is populated or path is correct.")
        return
        
    print(f"✅ Success! Parsed Bible file. Found {total_chunks} segments to process.")
    
    executor = ThreadPoolExecutor(max_workers=1)
    future_map = {}
    
    def get_filename(idx):
        return os.path.join(OUTPUT_DIR, f"chunk_{idx:05d}.wav")

    # Queue up the lookahead window (first 2 chunks)
    for i in range(min(2, total_chunks)):
        f = executor.submit(synthesize_worker, i, chunks[i], get_filename(i))
        future_map[i] = f

    print("\n--- Beginning Playback and Background Generation ---\n")
    
    for i in range(total_chunks):
        # Resolve the current index
        future = future_map[i]
        idx, wav_path, success, gen_time = future.result()
        
        # Submit the next lookahead item instantly so the queue never runs dry
        next_to_queue = i + 2
        if next_to_queue < total_chunks:
            f = executor.submit(synthesize_worker, next_to_queue, chunks[next_to_queue], get_filename(next_to_queue))
            future_map[next_to_queue] = f
            
        if success:
            print(f"📖 [Segment {i+1}/{total_chunks}] (Synth speed: {gen_time:.1f}s) Text snippet: \"{chunks[i][:60]}...\"")
            # Plays the file natively and blocks main thread until audio completes
            subprocess.run(["afplay", wav_path])
        else:
            print(f"\nSkipping segment {i} due to errors.")

    executor.shutdown()
    print("\n🎉 Reading complete!")

if __name__ == "__main__":
    main()
