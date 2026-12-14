"""
make_maps.py  -  generate ground-truth distortion maps for TID2013.

For every distorted image (e.g. i05_08_3.bmp) it:
  1. finds the matching reference image (I05.BMP)
  2. computes the SSIM map between reference and distorted image
  3. saves  distortion_map = 1 - SSIM_map  (0 = clean, 1 = heavily distorted)
     as a float32 .npy file, same name as the distorted image
  4. writes manifest.csv with: name, ref, dist_type, level, mos, mean_distortion

Run from anywhere (paths are resolved relative to this file):
    python SRC/make_maps.py
Or with explicit paths:
    python make_maps.py --root "../DATA/tid2013" --out "../DATA/maps"
"""
import argparse
import csv
import os
import re

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


def find_dir(root, keyword):
    """Find a sub-folder (any depth) whose name contains `keyword`, case-insensitive."""
    for dirpath, dirnames, _ in os.walk(root):
        for d in dirnames:
            if keyword in d.lower():
                return os.path.join(dirpath, d)
    raise FileNotFoundError(f"No folder containing '{keyword}' found under {root}")


def find_file(root, filename):
    """Find a file (any depth) by name, case-insensitive. Returns None if missing."""
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower() == filename.lower():
                return os.path.join(dirpath, f)
    return None


def load_mos(root):
    """Parse mos_with_names.txt -> {lowercase_filename: mos}. Empty dict if not found."""
    path = find_file(root, "mos_with_names.txt")
    mos = {}
    if path is None:
        print("Warning: mos_with_names.txt not found, MOS column will be empty.")
        return mos
    with open(path, "r", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            name = next((p for p in parts if p.lower().endswith(".bmp")), None)
            val = next((p for p in parts if p != name), None)
            if name is None:
                continue
            try:
                mos[name.lower()] = float(val)
            except (TypeError, ValueError):
                pass
    return mos


def to_array(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def distortion_map(ref, dist):
    """1 - SSIM map, averaged over the 3 colour channels, clipped to [0, 1]."""
    _, ssim_full = structural_similarity(
        ref, dist,
        channel_axis=2,
        data_range=255,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
        full=True,
    )
    ssim_map = ssim_full.mean(axis=2)
    return np.clip(1.0 - ssim_map, 0.0, 1.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    project = os.path.dirname(here)  # folder that contains SRC and DATA
    ap.add_argument("--root", default=os.path.join(project, "DATA", "tid2013"))
    ap.add_argument("--out", default=os.path.join(project, "DATA", "maps"))
    ap.add_argument("--previews", type=int, default=10,
                    help="number of PNG preview images to save (0 = none)")
    args = ap.parse_args()

    ref_dir = find_dir(args.root, "reference")
    dist_dir = find_dir(args.root, "distorted")
    print("Reference folder:", ref_dir)
    print("Distorted folder:", dist_dir)

    refs = {f.lower(): os.path.join(ref_dir, f) for f in os.listdir(ref_dir)}
    mos = load_mos(args.root)

    os.makedirs(args.out, exist_ok=True)
    preview_dir = os.path.join(args.out, "previews")
    if args.previews > 0:
        os.makedirs(preview_dir, exist_ok=True)

    pattern = re.compile(r"^i(\d+)_(\d+)_(\d+)\.bmp$", re.IGNORECASE)
    files = sorted(f for f in os.listdir(dist_dir) if pattern.match(f))
    print(f"Found {len(files)} distorted images (expected 3000)")

    rows, n_prev, skipped = [], 0, 0
    for i, fname in enumerate(files, 1):
        ref_id, d_type, level = (int(x) for x in pattern.match(fname).groups())
        ref_path = refs.get(f"i{ref_id:02d}.bmp")
        if ref_path is None:
            print(f"  [skip] no reference for {fname}")
            skipped += 1
            continue

        stem = os.path.splitext(fname)[0].lower()
        out_path = os.path.join(args.out, stem + ".npy")

        if os.path.exists(out_path):
            dmap = np.load(out_path)
        else:
            ref = to_array(ref_path)
            dist = to_array(os.path.join(dist_dir, fname))
            if ref.shape != dist.shape:
                print(f"  [skip] size mismatch for {fname}")
                skipped += 1
                continue
            dmap = distortion_map(ref, dist)
            np.save(out_path, dmap)

        if n_prev < args.previews and level == 5:
            Image.fromarray((dmap * 255).astype(np.uint8)).save(
                os.path.join(preview_dir, stem + "_map.png"))
            n_prev += 1

        rows.append({
            "name": fname.lower(),
            "ref": f"i{ref_id:02d}",
            "dist_type": d_type,
            "level": level,
            "mos": mos.get(fname.lower(), ""),
            "mean_distortion": float(dmap.mean()),
        })
        if i % 200 == 0:
            print(f"  processed {i}/{len(files)}")

    manifest = os.path.join(args.out, "manifest.csv")
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "ref", "dist_type", "level",
                                          "mos", "mean_distortion"])
        w.writeheader()
        w.writerows(rows)

    print(f"Done. {len(rows)} maps saved to {args.out}  (skipped {skipped})")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()