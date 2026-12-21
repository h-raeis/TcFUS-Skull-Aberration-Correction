"""Inspect a held-out transmission sample and optionally reconstruct skull sound speed."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = ROOT / "model" / "reference_run"
sys.path.insert(0, str(RUN / "code"))
from model import AttentionModel


def restore_time(data):
    # Reverse second differences of the float32 bit patterns without rounding.
    start = data["time_start"]
    differences = np.concatenate((np.diff(start, axis=-1), data["time_delta2"]), axis=-1)
    steps = np.cumsum(differences, axis=-1, dtype=np.uint32)
    bits = np.concatenate((start[..., :1], steps), axis=-1)
    return np.cumsum(bits, axis=-1, dtype=np.uint32).view(np.float32)


def load_temporal(sample_id):
    with (ROOT / "metadata/temporal_samples.csv").open(newline="") as f:
        row = next((r for r in csv.DictReader(f) if int(r["sample_id"]) == sample_id), None)
    if row is None:
        raise ValueError("Choose a held-out sample ID from metadata/temporal_samples.csv.")
    with np.load(ROOT / row["file"], allow_pickle=False) as data:
        rf = np.stack((data["amplitude"], restore_time(data)), axis=2)
        return row, rf, data["geometry"], data["valid"]


@torch.inference_mode()
def reconstruct(model, row, rf, geometry, valid, mask_file):
    mask = loadmat(mask_file)["skull_mask"]
    if mask.shape != (920, 920) or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a binary 920 x 920 skull mask.")
    if hashlib.sha256(mask.astype("uint8").tobytes()).hexdigest() != row["mask_sha256"]:
        raise ValueError("The local mask does not match the selected sample.")
    prediction = model(torch.from_numpy(rf)[None], torch.from_numpy(geometry)[None],
                       torch.from_numpy(valid)[None], torch.from_numpy(mask).float()[None, None])
    return np.where(mask, prediction[0, 0].numpy() * 1000 + 2500, np.nan)


def show_pressures():
    with np.load(HERE / "focal_maps.npz", allow_pickle=False) as data:
        print("Slice 201 target pressure (% of GT): GT, NN, Homogeneous, Water")
        for i in range(1, 6):
            x, y = data[f"focus_m_{i}"]
            ix = np.argmin(abs(data[f"x_m_{i}"] - x))
            iy = np.argmin(abs(data[f"y_m_{i}"] - y))
            pressure = data[f"envelope_maps_{i}"][ix, iy, [0, 1, 3, 2]]
            print(f"Target {i}: {np.round(100 * pressure / pressure[0], 2)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=201)
    parser.add_argument("--mask", type=Path, help="Local MATLAB mask for reconstruction")
    args = parser.parse_args()
    row, rf, geometry, valid = load_temporal(args.sample)
    print(f"Sample {args.sample}, {row['cq500_id']}, {row['series_folder']}/{row['dicom_file']}")
    print(f"RF shape: {rf.shape}, valid paths: {valid.sum()}/{valid.size}")
    if args.sample == 201:
        show_pressures()
    if args.mask is None:
        print("Temporal data loaded. Supply --mask to run the network.")
        return
    torch.set_num_threads(4)
    model = AttentionModel()
    checkpoint = torch.load(RUN / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    result = reconstruct(model, row, rf, geometry, valid, args.mask)
    path = ROOT / "data" / "predictions" / f"ss_{args.sample:04d}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, result)
    print("Sound speed (m/s) saved to", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
