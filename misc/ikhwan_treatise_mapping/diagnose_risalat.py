# Add these alternative shorter keys to your TREATISE_TITLES dict
ALTERNATIVE_KEYS = {
    6:  "الرسالة السادسة في النسبة",
    7:  "الرسالة السابعة في الصنائع",
    8:  "الرسالة الثامنة في الصنائع",
    9:  "الرسالة التاسعة في بيان",
    14: "الرسالة الرابعة عشرة في معنى",
    18: "الرسالة الرابعة من الجسمانيات في الاثار",
    27: "الرسالة الثالثة عشرة من الجسمانيات في كيفية",
    32: "الرسالة الاولى من النفسانيات في مبادئ",
    33: "الرسالة الثانية من النفسانيات في المبادئ",
    37: "الرسالة السادسة من النفسانيات في ماهية",
    41: "الرسالة العاشرة من النفسانيات في الحدود",
    43: "الرسالة الثانية من العلوم الناموسية في ماهية",
}

"""
diagnose_missing_treatises.py
==============================
Shows the actual text around where each missing treatise should appear,
based on the chunk positions of detected treatises.
"""

from pathlib import Path
import pandas as pd

# Rasa'il chunks, read from data/chunks.parquet (they used to be files in
# data/chunks_original/IkhwanSafa/IkhwanSafa.Rasail/). Maps chunk_id -> chunk text.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stylometry"))
from make_chunks import load_chunks
_chunks = load_chunks("original")
RASAIL = dict(zip(*_chunks.loc[_chunks.book == "IkhwanSafa.Rasail", ["chunk_id", "text"]].values.T))
BOUNDARIES_CSV = Path("pipeline_output/ikhwan_treatise_boundaries.csv")
MAP_CSV = Path("pipeline_output/ikhwan_chunk_treatise_map.csv")

def chunk_id_to_num(chunk_id: str) -> int:
    """Convert 'chunk_0042' to 42"""
    return int(chunk_id.split('_')[1])

def main():
    # Load the chunk→treatise map
    chunk_map = pd.read_csv(MAP_CSV)
    boundaries = pd.read_csv(BOUNDARIES_CSV)
    
    # Get all detected treatises and their chunk numbers
    detected = {}
    for _, row in boundaries.iterrows():
        chunk_num = chunk_id_to_num(row['chunk_id'])
        detected[row['treatise_num']] = chunk_num
    
    # Missing treatises
    all_treatises = set(range(1, 53))
    detected_set = set(detected.keys())
    missing = sorted(all_treatises - detected_set)
    
    print(f"Missing treatises: {missing}\n")
    print("=" * 80)
    
    # For each missing treatise, estimate where it should be
    for missing_num in missing:
        print(f"\n{'=' * 80}")
        print(f"TREATISE #{missing_num:02d} - MISSING")
        print(f"{'=' * 80}")
        
        # Find the chunk range where this treatise should be
        # It should be between the previous detected treatise and the next one
        prev_treatise = max([t for t in detected_set if t < missing_num], default=None)
        next_treatise = min([t for t in detected_set if t > missing_num], default=None)
        
        if prev_treatise:
            prev_chunk = detected[prev_treatise]
            print(f"Previous: Treatise #{prev_treatise:02d} at chunk_{prev_chunk:04d}")
            start_chunk = prev_chunk + 1
        else:
            start_chunk = 1
            print(f"Previous: (none - this is before the first detected treatise)")
        
        if next_treatise:
            next_chunk = detected[next_treatise]
            print(f"Next:     Treatise #{next_treatise:02d} at chunk_{next_chunk:04d}")
            end_chunk = next_chunk - 1
        else:
            end_chunk = 1437
            print(f"Next:     (none - this is after the last detected treatise)")
        
        print(f"\nExpected range: chunk_{start_chunk:04d} to chunk_{end_chunk:04d}")
        print(f"({end_chunk - start_chunk + 1} chunks to search)")
        
        # Show the first 800 chars of the first few chunks in this range
        chunks_to_show = min(3, end_chunk - start_chunk + 1)
        for i in range(chunks_to_show):
            chunk_num = start_chunk + i
            text = RASAIL.get(f"chunk_{chunk_num:04d}")
            
            if text is not None:
                
                print(f"\n--- chunk_{chunk_num:04d} (first 800 chars) ---")
                print(text[:800])
                print("...")

if __name__ == "__main__":
    main()