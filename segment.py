import numpy as np
import torch
import enlighten
from scipy.signal import find_peaks
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib
from scipy.spatial import distance

class Segmentor():
    def __init__(self, method, prominence, window_size):
        self.method = method
        self.prominence = prominence
        self.window_size = window_size
        self.feature_scaler = None

        if method   == "dist":
            self.feature_scaler = StandardScaler()
            self.feature_scaler.fit(np.vstack(features))

    def get_sample_second(self, frame_num):
        return round(frame_num / 50.0, 2)
    
    def get_signal(self, features):

        if self.method == "norm":
            norms = np.linalg.norm(features, axis=-1)
            signal = (norms - norms.mean()) / norms.std()
        elif self.method == "dist":
            dists = np.array([distance.cosine(features[i], features[i + 1]) for i in range(features.shape[0] - 1)])
            dist_scaler = StandardScaler()   
            signal = dist_scaler.fit_transform(dists.reshape(-1, 1)).squeeze()
        else:
            raise ValueError(f"{self.method} not supported.")
        
        return signal
    
    def smooth_signal(self, signal):
        kernel = np.ones(self.window_size) / self.window_size
        if self.method == "dist":
            signal_scaled = (signal - signal.mean()) / signal.std()
            signal_padded = np.pad(
                signal_scaled, ((self.window_size // 2) + 1,0), mode="edge"
            )
        else:
            signal_padded = np.pad(
                signal, (self.window_size // 2, self.window_size // 2), mode="edge"
            )
        signal_smooth = np.convolve(signal_padded, kernel, mode="valid")
        return signal_smooth

    def detect_peaks(self, signal_smooth):
        peaks, _ = find_peaks(signal_smooth, prominence=self.prominence)
        peaks = peaks.tolist() + [len(signal_smooth)]
        return peaks
    
    def segment(self, features):

        if self.feature_scaler is not None:
            features = self.feature_scaler.transform(features)

        signal = self.get_signal(features)
        signal_smooth = self.smooth_signal(signal)
        boundaries = self.detect_peaks(signal_smooth)
        return boundaries

    def save_boundaries(self, output_dir, features_dir, feature_file, boundaries):
        output_file = output_dir / feature_file.relative_to(features_dir).with_suffix('.list')
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w') as f:
            for b in boundaries:
                f.write(f"{self.get_sample_second(b)}\n")


def main(args):
    segmentor = Segmentor(args.method, args.prominence, args.window_size)
    output_dir = args.output_dir / args.feature_dir.parts[-2] / args.feature_dir.parts[-1] / f'{args.method}-prom-seg' / f'prominence_{args.prominence}_window_{args.window_size}'
    print(f"Saving segmentation results to: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    feat_dir = args.feature_dir
    feature_files = sorted(list(feat_dir.rglob("*.npy")))
    if args.sample_size is not None:
        feature_files = feature_files[:args.sample_size]

    manager = enlighten.get_manager()
    pbar = manager.counter(
        total=len(feature_files), 
        desc="Segmenting", 
        unit="files", 
        color="gold"
    )

    for f in feature_files:
        features = np.load(f)
        boundaries = segmentor.segment(features)
        segmentor.save_boundaries(output_dir, feat_dir, f, boundaries)
        pbar.update()
    
    pbar.close()
    manager.stop()


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(description="Segment features using Prom-seg.")
    parser.add_argument("method", type=str, choices=["dist", "norm"], help="Segmentation method to use.")
    parser.add_argument("feature_dir", type=Path, help="Directory containing feature .npy files.")
    parser.add_argument("output_dir", type=Path, help="Directory to save segmentation results.")
    parser.add_argument("window_size", type=int, default=5, help="Window size for smoothing.")
    parser.add_argument("prominence", type=float, help="Prominence parameters for peak detection.")
    parser.add_argument("--sample_size", type=int, default=None, help="Number of samples to process (for testing).")

    args = parser.parse_args()

    main(args)