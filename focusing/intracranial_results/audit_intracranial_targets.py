"""Filter existing focusing metrics by the enclosed intracranial cavity."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "focusing" / "recomputed"
OUTPUT.mkdir(exist_ok=True)
SOURCE = OUTPUT.parent / "test_results_attention"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    settings = loadmat(SOURCE / "settings.mat", simplify_cells=True)["settings"]
    run = Path(settings["checkpoint_file"]).parent
    split = json.loads((run / "split_info.json").read_text())
    manifest = pd.read_csv(run / "manifest.csv").set_index("sample_id")
    source_metrics = SOURCE / "focusing_metrics.csv"
    source_status = SOURCE / "target_status.csv"
    original_hashes = {str(p): digest(p) for p in (source_metrics, source_status)}
    metrics = pd.read_csv(source_metrics)
    statuses = pd.read_csv(source_status)
    status_lookup = statuses.set_index(["sample_id", "focal_index"]).status
    records = []
    cavity_checks = []
    for sample_id in np.atleast_1d(settings["sample_ids"]):
        sample_id = int(sample_id)
        row = manifest.loc[sample_id]
        data = loadmat(
            ROOT / split["data_folder"] / row["filename"],
            variable_names=["target_file", "x_m", "y_m", "skull_mask"],
            simplify_cells=True,
        )
        maps = loadmat(
            ROOT / "data" / "acoustic_maps" / f"sdata_{sample_id:04d}.mat",
            variable_names=["EnvelopeMask_Val", "SkullMask_Val"],
            simplify_cells=True,
        )
        envelope = maps["EnvelopeMask_Val"].astype(bool)
        bone = maps["SkullMask_Val"].astype(bool)
        assert np.array_equal(bone, data["skull_mask"].astype(bool))
        x = np.asarray(data["x_m"]).ravel()
        y = np.asarray(data["y_m"]).ravel()
        cavities = []
        for connectivity in (1, 2):
            structure = ndimage.generate_binary_structure(2, connectivity)
            holes = ndimage.binary_fill_holes(envelope, structure=structure) & ~envelope
            labels, _ = ndimage.label(holes, structure=structure)
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            largest = int(np.argmax(sizes))
            assert sizes[largest] > 1000, f"No enclosed cavity for sample {sample_id}"
            cavities.append(labels == largest)
        cavity_checks.append({
            "sample_id": sample_id,
            "intracranial_pixels": int(cavities[1].sum()),
            "connectivity_disagreement_pixels": int(np.count_nonzero(cavities[0] != cavities[1])),
        })
        for focal_index, prescribed in enumerate(settings["focal_points_m"], 1):
            job_path = SOURCE / "jobs" / f"sample_{sample_id:04d}_target_{focal_index:02d}.mat"
            job = loadmat(job_path, simplify_cells=True)["job"]
            previous_status = str(status_lookup.loc[(sample_id, focal_index)])
            ix = int(np.argmin(abs(x - prescribed[0])))
            iy = int(np.argmin(abs(y - prescribed[1])))
            snapped = np.array([x[ix], y[iy]])
            assert np.allclose(snapped, job["focus_m"], rtol=0, atol=1e-12)
            if bone[ix, iy]:
                location = "bone"
            elif cavities[1][ix, iy]:
                location = "intracranial"
            elif envelope[ix, iy]:
                location = "water_cavity_in_skull_wall"
            else:
                location = "outside_intracranial_cavity"
            assert cavities[0][ix, iy] == cavities[1][ix, iy], "Ambiguous target topology"
            records.append({
                "sample_id": sample_id, "subject_id": row["subject_id"],
                "focal_index": focal_index,
                "prescribed_x_m": prescribed[0], "prescribed_y_m": prescribed[1],
                "focus_x_m": snapped[0], "focus_y_m": snapped[1],
                "location": location, "previous_status": previous_status,
                "included": location == "intracranial" and previous_status == "complete",
            })
    audit = pd.DataFrame(records)
    keys = ["sample_id", "focal_index"]
    selected = audit.loc[audit.included, keys]
    filtered = metrics.merge(selected, on=keys, how="inner", validate="many_to_one")
    assert len(audit) == len(statuses)
    assert not audit.duplicated(keys).any()
    columns = ["sample_id", "focal_index", "case_name", "target_ratio_to_GT",
               "focal_error_m", "focal_area_mm2", "focal_iou_GT"]
    for path, original_hash in original_hashes.items():
        assert digest(Path(path)) == original_hash
    filtered[columns].to_csv(OUTPUT / "focusing_metrics.csv", index=False)
    print(f"Retained {len(selected)} of {len(audit)} prescribed slice-target pairs.")


if __name__ == "__main__":
    main()
