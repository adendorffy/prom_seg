import numpy as np
import torch
from tqdm import tqdm
from scipy.signal import find_peaks
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib
from scipy.spatial import distance


def get_sample_second(frame_num):
    return round(frame_num / 50.0, 2)

def save_boundaries(save_dir, feat_dir, boundaries, feature_files):

    save_dir.mkdir(parents=True, exist_ok=True)
    for b, f in zip(boundaries, feature_files):
        save_path = save_dir / f.relative_to(feat_dir).parent / f"{f.stem}.list"
        save_path.parent.mkdir(parents=True, exist_ok=True) 
        with open(save_path, "w") as f_out:
            for b_i in b:
                f_out.write(f"{get_sample_second(b_i)}\n")

def dist_promseg(features, prominence, window_size):

    features_stack = np.vstack(features)
    scaler = StandardScaler()
    scaler.fit(features_stack)
    
    boundaries = []
    for f in tqdm(features, desc="Segmenting features"):
        f_scaled = scaler.transform(f)
        dists = np.array([distance.cosine(f_scaled[i], f_scaled[i + 1]) for i in range(f_scaled.shape[0] - 1)])
        dist_scaler = StandardScaler()   
        dists_scaled = dist_scaler.fit_transform(dists.reshape(-1, 1)).squeeze()

        kernel = np.ones(window_size) / window_size
        dists_padded = np.pad(
            dists_scaled, ((window_size // 2) + 1,0), mode="edge"
        )
        dists_smoothed = np.convolve(dists_padded, kernel, mode="valid")

        peaks, _ = find_peaks(dists_smoothed, prominence=prominence)
        peaks =  peaks.tolist() + [len(f_scaled)]
        boundaries.append(peaks)

    return boundaries

def norm_promseg(features, prominence, window_size):

    boundaries = []
    for f in features:
        norms = np.linalg.norm(f, axis=-1)
        norms = (norms - norms.mean()) / norms.std()
        kernel = np.ones(window_size) / window_size
        norms_padded = np.pad(
            norms, (window_size // 2, window_size // 2), mode="edge"
        )
        norms_smooth = np.convolve(norms_padded, kernel, mode="valid")
        peaks, _ = find_peaks(norms_smooth, prominence=prominence)

        peaks = peaks.tolist() + [len(f)]
        boundaries.append(peaks)

    return boundaries


def segment_features(method, feature_dir, prominence, window_size, sample_size = None):

    feature_files = list(Path(feature_dir).rglob("*.npy"))
    save_dir = Path("boundaries") / "/".join(feature_dir.parts[2:]) / method / f"prominence_{prominence}_window_{window_size}"

    features = [np.load(f) for f in tqdm(feature_files, desc="Loading features")]
    if sample_size is not None:
        features = features[:sample_size]

    if method == "dist-prom-seg":
        boundaries = dist_promseg(features, prominence, window_size)
    elif method == "norm-prom-seg":
        boundaries = norm_promseg(features, prominence, window_size)
    else:
        raise ValueError(f"{method} not supported.")
    
    save_boundaries(save_dir, feature_dir, boundaries, feature_files)
    print(f"Segmentation completed. Boundaries saved to {save_dir}")
    
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Segment features using Prom-seg.")
    parser.add_argument("method", type=str, choices=["dist-prom-seg", "norm-prom-seg"], help="Segmentation method to use.")
    parser.add_argument("feature_dir", type=Path, help="Directory containing feature .npy files.")
    parser.add_argument("window_size", type=int, default=5, help="Window size for smoothing.")
    parser.add_argument("prominence", type=float, help="Prominence parameters for peak detection.")
    parser.add_argument("--sample_size", type=int, default=None, help="Number of samples to process (for testing).")

    args = parser.parse_args()

    segment_features(args.method, args.feature_dir, args.prominence, args.window_size, args.sample_size)