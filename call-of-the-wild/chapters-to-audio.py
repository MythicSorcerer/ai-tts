import os
import re
import time
import numpy as np
import soundfile as sf
from kokoro_mlx import KokoroTTS

# Use the exact Gutenberg file name you downloaded
BOOK_FILE = "book.txt"
OUTPUT_DIR = "chapters"
VOICE = "af_heart"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Initializing KokoroTTS Engine...")
tts = KokoroTTS.from_pretrained()

# Slices text into safe paragraph groups (~1200 chars) so the phonemizer stays blazing fast
def chunk_text_by_paragraphs(text, max_chars=1200):
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = ""
    for para in paragraphs:
        para = para.strip().replace("\n", " ")
        if not para:
            continue
        if len(current_chunk) + len(para) < max_chars:
            current_chunk += " " + para
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = para
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

# 1. Read Project Gutenberg plain text
print(f"Reading {BOOK_FILE}...")
with open(BOOK_FILE, "r", encoding="utf-8") as f:
    content = f.read()

# 2. Split on major Chapter Titles (Gutenberg uses "CHAPTER I.", "CHAPTER II.", etc.)
CHAPTER_PATTERN = re.compile(r'(?=(?:^[ \t]*)CHAPTER\s+(?:I|II|III|IV|V|VI|VII)\.)', re.IGNORECASE | re.MULTILINE)
raw_chapters = CHAPTER_PATTERN.split(content)

# Filter out the Project Gutenberg legal header and license prefaces
chapters = [c.strip() for c in raw_chapters if len(c.strip()) > 1000]

print(f"Detected {len(chapters)} major chapters to synthesize.\n")

# 3. Sprint through chapters using direct Apple Silicon Unified Memory
for ch_idx, ch_text in enumerate(chapters):
    first_line = ch_text.split("\n")[0].strip()
    # Create an orderly filename
    clean_title = re.sub(r'[^a-zA-Z0-9\s-]', '', first_line)[:25].strip().replace(" ", "_")
    output_filename = os.path.join(OUTPUT_DIR, f"Chapter_{ch_idx+1}_{clean_title}.wav")
    
    print(f"🎙️ Processing Chapter {ch_idx+1}/{len(chapters)}: \"{first_line}\"")
    
    sub_chunks = chunk_text_by_paragraphs(ch_text)
    chapter_audio_arrays = []
    start_ch_time = time.time()
    
    for sub_idx, chunk in enumerate(sub_chunks):
        # Call generate and extract the underlying audio array property
        result = tts.generate(chunk, voice=VOICE, sample_rate=24000)
        chapter_audio_arrays.append(result.audio)
        
        print(f"\r  └─ Synthesizing text: {sub_idx+1}/{len(sub_chunks)} paragraphs complete...", end="", flush=True)   
       
    # Combine the native NumPy arrays back together seamlessly
    print("\n  └─ Rendering master file track...")
    master_chapter_array = np.concatenate(chapter_audio_arrays, axis=0)
    sf.write(output_filename, master_chapter_array, 24000)
    
    elapsed = time.time() - start_ch_time
    print(f"  ✅ Complete -> {output_filename} (Took {elapsed:.1f}s)\n")

print("🎉 All 7 chapters generated successfully!")
