"""
dataset.py  -  PyTorch Dataset for (distorted image -> distortion map) on TID2013.

Key points
  * Uses DATA/maps/manifest.csv written by make_maps.py
  * Splits BY REFERENCE IMAGE (all 120 distorted versions of a scene stay in the
    same split), so no scene leaks between train / val / test.
  * Training: random crops + random horizontal flip (applied to image AND map).
  * Val / test: the full image (512 x 384), no augmentation.

Quick check (prints the split and one batch shape):
    python SRC/dataset.py
"""
import csv
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
DEFAULT_IMG_DIR = os.path.join(PROJECT, "DATA", "tid2013", "distorted_images")
DEFAULT_MAP_DIR = os.path.join(PROJECT, "DATA", "maps")


def read_manifest(map_dir=DEFAULT_MAP_DIR):
    with open(os.path.join(map_dir, "manifest.csv"), newline="") as f:
        return list(csv.DictReader(f))


def split_references(refs, n_val=3, n_test=5, seed=42):
    """Shuffle reference ids with a fixed seed and cut into train / val / test."""
    refs = sorted(set(refs))
    rng = random.Random(seed)
    rng.shuffle(refs)
    test = refs[:n_test]
    val = refs[n_test:n_test + n_val]
    train = refs[n_test + n_val:]
    return sorted(train), sorted(val), sorted(test)


class TIDMapDataset(Dataset):
    """
    Returns (image, dmap, mos)
        image : float32 tensor (3, H, W), values in [0, 1]
        dmap  : float32 tensor (1, H, W), values in [0, 1]  (1 - SSIM map)
        mos   : float (nan if missing) - used later for score-level evaluation
    """

    def __init__(self, rows, img_dir=DEFAULT_IMG_DIR, map_dir=DEFAULT_MAP_DIR,
                 train=True, crop=128, crops_per_image=1):
        self.rows = rows
        self.map_dir = map_dir
        self.train = train
        self.crop = crop
        # train: repeat each image so one epoch sees several random crops of it
        self.repeat = crops_per_image if train else 1
        # case-insensitive lookup: lowercase name -> real file path
        self.img_paths = {f.lower(): os.path.join(img_dir, f)
                          for f in os.listdir(img_dir)}

    def __len__(self):
        return len(self.rows) * self.repeat

    def __getitem__(self, idx):
        row = self.rows[idx % len(self.rows)]
        name = row["name"]                      # e.g. i05_08_3.bmp (lowercase)
        img = np.asarray(Image.open(self.img_paths[name]).convert("RGB"),
                         dtype=np.float32) / 255.0            # (H, W, 3)
        dmap = np.load(os.path.join(self.map_dir,
                                    os.path.splitext(name)[0] + ".npy"))  # (H, W)

        if self.train:
            h, w = dmap.shape
            c = self.crop
            top = random.randint(0, h - c)
            left = random.randint(0, w - c)
            img = img[top:top + c, left:left + c]
            dmap = dmap[top:top + c, left:left + c]
            if random.random() < 0.5:           # same flip for image and map
                img = img[:, ::-1]
                dmap = dmap[:, ::-1]

        img_t = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        map_t = torch.from_numpy(np.ascontiguousarray(dmap[None, ...]))
        mos = float(row["mos"]) if row["mos"] not in ("", None) else float("nan")
        return img_t, map_t, mos


def get_loaders(batch_size=16, crop=128, crops_per_image=4, num_workers=0,
                seed=42, img_dir=DEFAULT_IMG_DIR, map_dir=DEFAULT_MAP_DIR):
    rows = read_manifest(map_dir)
    train_refs, val_refs, test_refs = split_references(
        [r["ref"] for r in rows], seed=seed)

    def pick(refs):
        s = set(refs)
        return [r for r in rows if r["ref"] in s]

    train_ds = TIDMapDataset(pick(train_refs), img_dir, map_dir, train=True,
                             crop=crop, crops_per_image=crops_per_image)
    val_ds = TIDMapDataset(pick(val_refs), img_dir, map_dir, train=False)
    test_ds = TIDMapDataset(pick(test_refs), img_dir, map_dir, train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True)
    # full images: keep batch small
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False,
                             num_workers=num_workers)
    info = {"train_refs": train_refs, "val_refs": val_refs, "test_refs": test_refs}
    return train_loader, val_loader, test_loader, info


if __name__ == "__main__":
    train_loader, val_loader, test_loader, info = get_loaders()
    print("Train refs:", info["train_refs"])
    print("Val refs:  ", info["val_refs"])
    print("Test refs: ", info["test_refs"])
    print(f"Images -> train {len(train_loader.dataset)} (with crop repeats), "
          f"val {len(val_loader.dataset)}, test {len(test_loader.dataset)}")

    x, y, mos = next(iter(train_loader))
    print("Train batch  image:", tuple(x.shape), " map:", tuple(y.shape))
    print("  image range:", float(x.min()), "to", float(x.max()))
    print("  map range:  ", float(y.min()), "to", float(y.max()))

    xv, yv, _ = next(iter(val_loader))
    print("Val batch    image:", tuple(xv.shape), " map:", tuple(yv.shape))