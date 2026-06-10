import soundfile as sf
import re
from pathlib import Path
from kokoro_mlx import KokoroTTS
from datetime import timedelta

# Initialize the TTS pipeline
print("Initializing KokoroTTS...")
tts = KokoroTTS.from_pretrained()

# Create output directory
output_dir = Path("./book")
output_dir.mkdir(exist_ok=True)

# Read the book file
print("Reading book.txt...")
with open("book.txt", "r", encoding="utf-8") as f:
    content = f.read()

# Define the section titles and their roman numerals
sections = [
    "I - Into the Primitive",
    "II - The Law of Club and Fang",
    "III - The Dominant Primordial Beast",
    "IV - Who Has Won to Mastership",
    "V - The Toil of Trace and Trail",
    "VI - For the Love of a Man",
    "VII - The Sounding of the Call"
]

# Split content by sections
# Pattern: 2 blank lines + section header + 2 blank lines
current_section = 0
section_contents = {i: "" for i in range(len(sections))}

# Split by the section headers
parts = re.split(r'\n\n+', content)

# Rebuild sections by finding headers
current_idx = 0
for i, part in enumerate(parts):
    # Check if this part starts with a section header
    for j, section_title in enumerate(sections):
        if part.strip().startswith(section_title):
            current_idx = j
            # Remove the header from the content
            part = part.replace(section_title, "").strip()
            break
    
    if part.strip():
        section_contents[current_idx] += part + "\n\n"

# Generate audio for each section
print(f"\nGenerating {len(sections)} audio files...\n")

for idx, section_title in enumerate(sections):
    text = section_contents[idx].strip()
    
    if not text:
        print(f"⚠️  Section {idx + 1}: {section_title} - No content found")
        continue
    
    # Create filename: remove special characters and replace spaces with underscores
    filename = f"{idx + 1:02d}_{section_title.replace(' - ', '_').replace(' ', '_').lower()}.wav"
    filepath = output_dir / filename
    
    print(f"Processing Section {idx + 1}/{len(sections)}: {section_title}")
    print(f"  Text length: {len(text)} characters")
    
    try:
        # Generate audio
        result = tts.save(
            text,
            str(filepath),
            voice="af_heart",
            sample_rate=48000
        )
        
        # Convert duration to readable format
        duration = result.duration
        minutes = int(duration // 60)
        seconds = duration % 60
        
        print(f"  ✓ Generated: {filename}")
        print(f"  Duration: {minutes}m {seconds:.1f}s ({duration:.2f}s)")
        print()
        
    except Exception as e:
        print(f"  ✗ Error generating {filename}: {e}")
        print()

print(f"Done! Audio files saved to {output_dir.absolute()}/")
