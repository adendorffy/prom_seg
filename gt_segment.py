import numpy as np
from tqdm import tqdm
from pathlib import Path
import joblib
import textgrids

def get_sample_second(frame_num):
    return round(frame_num / 50.0, 2)

def save_boundaries(save_dir, feat_dir, boundaries, feature_files):

    save_dir.mkdir(parents=True, exist_ok=True)
    for b, f in zip(boundaries, feature_files):
        save_path = save_dir / f.relative_to(feat_dir).parent / f"{f.stem}.list"
        save_path.parent.mkdir(parents=True, exist_ok=True) 
        with open(save_path, "w") as f_out:
            if not isinstance(b, list):
                b = [b]
            for b_i in b:
                f_out.write(f"{b_i:.2f}\n")

def get_boundaries(align_files, align_type):

    boundaries = []
    for align_file in tqdm(align_files, desc="Extracting boundaries from TextGrids"):
        tg = textgrids.TextGrid(str(align_file))

        bounds = []
        for interval in tg[align_type]:
            if interval.text.strip():
                bounds.append(float(interval.xmax))

        boundaries.append(bounds)

    return boundaries


def segment_features(align_dir, align_type):

    save_dir = Path("boundaries") / "/".join(align_dir.parts[3:]) / align_type 
    align_files = list(align_dir.rglob("*.TextGrid"))
    boundaries = get_boundaries(align_files, align_type)

    save_boundaries(save_dir, align_dir, boundaries, align_files)
    print(f"Segmentation completed. Boundaries saved to {save_dir}")
    
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Segment features using Prom-seg.")
    parser.add_argument("align_dir", type=Path, help="Directory containing TextGrid files for alignment.")
    parser.add_argument("align_type", type=str, help="Name of the tier in TextGrid to extract boundaries from.")

    args = parser.parse_args()

    segment_features(args.align_dir, args.align_type)

