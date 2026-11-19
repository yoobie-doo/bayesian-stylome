

# Complete mapping: global_treatise_number -> (section, internal_ordinal, title_phrase)
# Extracted from your risalat_names.txt
TREATISE_TITLES = {
    # ═══════════════════════════════════════════════════════════════
    # SECTION 1: القسم الرياضي (Mathematics) — Global 1-14
    # ═══════════════════════════════════════════════════════════════
    1:  "الرسالة الاولى في العدد",
    2:  "الرسالة الثانية الموسومة بجومطريا في الهندسة",
    3:  "الرسالة الثالثة الموسومة بالاسطرنوميا في علم النجوم",
    4:  "الرسالة الرابعة في الجغرافيا",
    5:  "الرسالة الخامسة في الموسيقى",
    6:  "نسبة عددية",
    7:  "الرسالة السابعة في الصناءع العلمية",
    8:  "الرسالة الثامنة في الصناءع العملية",
    9:  "الرسالة التاسعة في بيان الءخلاق",
    10: "الرسالة العاشرة في ايساغوجي",
    11: "الرسالة الحادية عشرة في المقولات العشر",
    12: "الرسالة الثانية عشرة في معنى بارامانياس",
    13: "الرسالة الثالثة عشرة في معنى انولوطيقا",
    14: "الرسالة الرابعة عشرة في معنى انولوطيقا",
    
    # ═══════════════════════════════════════════════════════════════
    # SECTION 2: الجسمانيات الطبيعيات (Natural Sciences) — Global 15-31
    # ═══════════════════════════════════════════════════════════════
    15: "الرسالة الاولى في بيان الهيولى والصورة والحركة",
    16: "الرسالة الثانية من الجسمانيات",
    17: "الرسالة الثالثة من الجسمانيات",
    18: "الرسالة الرابعة من الجسمانيات",
    19: "الرسالة الخامسة من الجسمانيات",
    20: "الرسالة السادسة من الجسمانيات",
    21: "الرسالة السابعة من الجسمانيات",
    22: "الرسالة الثامنة من الجسمانيات",
    23: "الرسالة التاسعة من الجسمانيات",
    24: "الرسالة العاشرة من الجسمانيات",
    25: "الرسالة الحادية عشرة من الجسمانيات",
    26: "الرسالة الثانية عشرة من الجسمانيات",
    27: "الرسالة الثالثة عشرة من الجسمانيات",
    28: "الرسالة الرابعة عشرة من الجسمانيات",
    29: "الرسالة الخامسة عشرة من الجسمانيات",
    30: "الرسالة السادسة عشرة من الجسمانيات",
    31: "الرسالة السابعة عشرة من الجسمانيات",
    
    # ═══════════════════════════════════════════════════════════════
    # SECTION 3: النفسانيات العقليات (Psychology/Intellect) — Global 32-41
    # ═══════════════════════════════════════════════════════════════
    32: "الرسالة الاولى من النفسانيات",
    33: "الرسالة الثانية من النفسانيات في المبادئ العقلية على راي اخوان الصفاء",
    34: "الرسالة الثالثة في معنى قول الحكماء ان العالم انسان كبير",
    35: "الرسالة الرابعة من النفسانيات",
    36: "الرسالة الخامسة من النفسانيات",
    37: "الرسالة السادسة من النفسانيات",
    38: "الرسالة السابعة من النفسانيات",
    39: "الرسالة الثامنة من النفسانيات",
    40: "الرسالة التاسعة من النفسانيات",
    41: "الرسالة العاشرة من النفسانيات",
    
    # ═══════════════════════════════════════════════════════════════
    # SECTION 4: العلوم الناموسية (Theology/Law) — Global 42-52
    # ═══════════════════════════════════════════════════════════════
    42: "الرسالة الاولى في الاراء والديانات",
    43: "الرسالة الثانية من العلوم الناموسية",
    44: "الرسالة الثالثة من العلوم الناموسية",
    45: "الرسالة الرابعة من العلوم الناموسية",
    46: "الرسالة الخامسة من العلوم الناموسية",
    47: "الرسالة السادسة من العلوم الناموسية",
    48: "الرسالة السابعة من العلوم الناموسية",
    49: "الرسالة الثامنة من العلوم الناموسية",
    50: "الرسالة التاسعة من العلوم الناموسية",
    51: "الرسالة العاشرة من العلوم الناموسية",
    52: "الرسالة الحادية عشرة من العلوم الناموسية",
}

"""
detect_treatises_v3.py
======================
Simple substring-based treatise detection using the 52 known titles.
No complex ordinal regex. No sequence validation needed — the titles are unique.
"""

import re
from pathlib import Path
import pandas as pd

# ==============================================================================
# 1. NORMALIZATION (must match your chunk normalization exactly)
# ==============================================================================
def normalize(text: str) -> str:
    """Normalize text to match chunk normalization:
    - Remove diacritics (fatha, kasra, damma, shadda, sukun, tanwin)
    - Unify alef forms (أ إ آ ٱ → ا)
    - Unify ya forms (ي ى → ي)  # optional but recommended
    - Remove tatweel
    """
    # Remove diacritics
    text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
    # Unify alef
    text = re.sub(r'[أإآٱ]', 'ا', text)
    # Unify ya
    text = text.replace('ى', 'ي')
    # Remove tatweel
    text = text.replace('\u0640', '')
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ==============================================================================
# 2. BUILD SEARCH KEYS
# ==============================================================================
# For each treatise, normalize the title and take first ~50 chars as search key.
# 50 chars is long enough to be unique, short enough to survive minor variations.
SEARCH_KEYS = {}
for treatise_num, title in TREATISE_TITLES.items():
    normalized = normalize(title)
    # Take first 50 chars as the search key
    key = normalized[:50]
    SEARCH_KEYS[treatise_num] = key

# Sort keys by length (longest first) so more specific matches win
# Actually, since each key is unique to its treatise, order doesn't matter
# But we'll iterate in treatise order for determinism

# ==============================================================================
# 3. SCAN CHUNKS
# ==============================================================================
# Rasa'il chunks, read from data/chunks.parquet (they used to be files in
# data/chunks_original/IkhwanSafa/IkhwanSafa.Rasail/). Maps chunk_id -> chunk text.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stylometry"))
from make_chunks import load_chunks
_chunks = load_chunks("original")
RASAIL = dict(zip(*_chunks.loc[_chunks.book == "IkhwanSafa.Rasail", ["chunk_id", "text"]].values.T))
RASAIL_DIR = RASAIL  # name kept; now a dict chunk_id -> text
MAX_SEARCH_CHARS = 1500  # Treatise titles appear in first ~1500 chars

def scan_chunks(rasail_dir: Path):
    """Scan all chunks and return list of (chunk_id, treatise_num)."""
    chunk_files = sorted(rasail_dir)   # chunk ids
    print(f"Scanning {len(chunk_files)} chunks against {len(SEARCH_KEYS)} treatise keys...\n")
    
    detections = []
    chunks_with_detection = set()
    
    for chunk_id in chunk_files:
        text = rasail_dir[chunk_id]
        
        # Only search in the first MAX_SEARCH_CHARS (treatise openings are at the start)
        search_region = normalize(text[:MAX_SEARCH_CHARS])
        
        # Try each treatise key
        for treatise_num, key in SEARCH_KEYS.items():
            if key in search_region:
                detections.append({
                    'chunk_id': chunk_id,
                    'treatise_num': treatise_num,
                    'matched_key': key,
                })
                chunks_with_detection.add(chunk_id)
                break  # One treatise per chunk (they don't overlap)
    
    return detections, chunks_with_detection, len(chunk_files)

# ==============================================================================
# 4. BUILD CHUNK → TREATISE MAP (with interpolation)
# ==============================================================================
def build_chunk_map(detections, rasail_dir: Path):
    """
    Assign every chunk to a treatise.
    Chunks between two boundaries inherit the earlier boundary's treatise.
    Chunks before the first boundary get NaN.
    """
    all_chunks = sorted(rasail_dir)
    
    # Build boundary dict
    boundary_map = {d['chunk_id']: d['treatise_num'] for d in detections}
    
    rows = []
    current_treatise = None
    for chunk_id in all_chunks:
        if chunk_id in boundary_map:
            current_treatise = boundary_map[chunk_id]
            role = 'boundary'
        else:
            role = 'interior' if current_treatise is not None else 'pre_first'
        rows.append({
            'chunk_id': chunk_id,
            'treatise_num': current_treatise,
            'role': role,
        })
    
    return pd.DataFrame(rows)

# ==============================================================================
# 5. MAIN
# ==============================================================================
def main():
    rasail_dir = RASAIL_DIR
    out_dir = Path("pipeline_output")
    out_dir.mkdir(exist_ok=True)
    
    # Scan
    detections, chunks_with_detection, total_chunks = scan_chunks(rasail_dir)
    
    print(f"✓ Found {len(detections)} treatise boundaries in {len(chunks_with_detection)} chunks\n")
    
    # Report detected treatises
    detected_nums = sorted([d['treatise_num'] for d in detections])
    print(f"Treatises detected ({len(detected_nums)}/52):")
    print(detected_nums)
    
    missing = sorted(set(range(1, 53)) - set(detected_nums))
    if missing:
        print(f"\n⚠ Missing treatises ({len(missing)}): {missing}")
        print("  These need manual inspection — their opening formula may differ.")
    
    # Save boundaries
    df_bounds = pd.DataFrame(detections)
    df_bounds.to_csv(out_dir / "ikhwan_treatise_boundaries.csv", index=False)
    print(f"\n✓ Saved boundaries: {out_dir / 'ikhwan_treatise_boundaries.csv'}")
    
    # Build and save full chunk map
    df_map = build_chunk_map(detections, rasail_dir)
    df_map.to_csv(out_dir / "ikhwan_chunk_treatise_map.csv", index=False)
    print(f"✓ Saved chunk→treatise map: {out_dir / 'ikhwan_chunk_treatise_map.csv'}")
    
    # Summary
    print("\n" + "=" * 70)
    print("COVERAGE SUMMARY")
    print("=" * 70)
    print(f"Total chunks: {total_chunks}")
    print(f"Chunks with detected boundary: {len(chunks_with_detection)}")
    print(f"Chunks assigned to a treatise: {df_map['treatise_num'].notna().sum()}")
    print(f"Chunks before first boundary: {(df_map['role'] == 'pre_first').sum()}")
    
    # Show first few detections for verification
    print("\n" + "=" * 70)
    print("All DETECTIONS (for manual verification)")
    print("=" * 70)
    for d in detections:
        print(f"  {d['chunk_id']}  →  Treatise #{d['treatise_num']:02d}  |  {d['matched_key'][:40]}...")

if __name__ == "__main__":
    main()