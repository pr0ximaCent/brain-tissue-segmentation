"""Download the brain slices and split them by person.

    python -m tissue.data
"""

import argparse
import tarfile
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

URL = "https://huggingface.co/datasets/DalcaLab/neurite-oasis/resolve/main/neurite-oasis.2d.v1.0.tar?download=true"
CLASSES = ("other", "cortex", "deep grey matter", "white matter", "fluid spaces")


def download(root="data"):
    """Fetch and unpack the 25 MB archive. Does nothing if it is already there."""
    folder = Path(root) / "oasis2d"
    if (folder / "subjects.txt").exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    archive = Path(root) / "oasis2d.tar"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(folder, filter="data")
    archive.unlink()
    return folder


def split_subjects(names, seed=0):
    """70% training, 10% validation, 20% test. OASIS_OAS1_0001_MR1 and _MR2 are the same person and stay together."""
    people = sorted({n.rsplit("_", 1)[0] for n in names})
    people = np.random.default_rng(seed).permutation(people).tolist()
    n_val, n_test = max(1, round(0.1 * len(people))), max(1, round(0.2 * len(people)))
    part = {p: "val" if i < n_val else "test" if i < n_val + n_test else "train" for i, p in enumerate(people)}
    return {k: sorted(n for n in names if part[n.rsplit("_", 1)[0]] == k) for k in ("train", "val", "test")}


def load(folder, names):
    """Return skull-stripped slices [n, 192, 160] and labels of the same size. Outside the brain both are 0."""
    images, labels = [], []
    for n in names:
        x = np.squeeze(nib.load(Path(folder) / n / "slice_norm.nii.gz").get_fdata(dtype=np.float32))
        y = np.squeeze(np.asarray(nib.load(Path(folder) / n / "slice_seg4.nii.gz").dataobj)).astype(np.int64)
        images.append(np.rot90(x).copy())
        labels.append(np.rot90(np.where(x > 0, y, 0)).copy())
    return torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(labels))


def load_splits(root="data", limit=None):
    folder = download(root)
    split = split_subjects(sorted(p.name for p in folder.glob("OASIS_*")))
    if limit:
        split = {k: v[:limit] for k, v in split.items()}
    return {k: load(folder, v) for k, v in split.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    print({k: len(v[0]) for k, v in load_splits(p.parse_args().data).items()})
