# nico_dg_loader.py

import io
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info
import random


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def _list_domains(out_dir: Path) -> List[str]:
    # Domains are directories; ignore mapping files at top-level
    return sorted(
        d.name for d in out_dir.iterdir()
        if d.is_dir()
    )


def _list_category_h5s(split_dir: Path) -> List[Path]:
    if not split_dir.exists():
        return []
    return sorted(p for p in split_dir.glob("*.h5") if p.is_file())


class _H5Cache:
    """
    Worker-local HDF5 file handle cache.
    Ensures each DataLoader worker opens its own file handles.
    """
    def __init__(self):
        self._handles: Dict[str, h5py.File] = {}

    def get(self, path: str) -> h5py.File:
        h = self._handles.get(path)
        if h is None:
            # swmr read mode for safe concurrent reads
            h = h5py.File(path, "r", swmr=True, libver="latest")
            self._handles[path] = h
        return h

    def close_all(self):
        for f in self._handles.values():
            try:
                f.close()
            except Exception:
                pass
        self._handles.clear()


# one cache per worker
_WORKER_CACHES: Dict[int, _H5Cache] = {}


def _get_worker_cache() -> _H5Cache:
    wi = get_worker_info()
    key = wi.id if wi is not None else -1  # -1 for main thread
    cache = _WORKER_CACHES.get(key)
    if cache is None:
        cache = _H5Cache()
        _WORKER_CACHES[key] = cache
    return cache


def _pil_resize_crop_224(img: Image.Image, size: int = 224) -> Image.Image:
    # Step 1: resize shortest side to 256 (keeping aspect ratio)
    w, h = img.size
    if w < h:
        new_w = 256
        new_h = int(round(h * 256 / w))
    else:
        new_h = 256
        new_w = int(round(w * 256 / h))
    img = img.resize((new_w, new_h), Image.BILINEAR)

    # Step 2: center-crop to 224x224
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    return img


def _to_tensor(img: Image.Image, normalize: bool = True) -> torch.Tensor:
    # PIL -> float tensor [C,H,W] in [0,1]; optional normalize with ImageNet stats
    arr = np.array(img, dtype=np.uint8)  # HWC, uint8
    if arr.ndim == 2:  # grayscale -> RGB
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.shape[2] == 4:  # RGBA -> RGB
        arr = arr[..., :3]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    if normalize:
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        tensor = (tensor - mean) * (1.0 / std)
    return tensor


class NicoPerDomainDataset(Dataset):
    """
    Indexable dataset that concatenates all category H5 files for a given domain/split.
    Each index maps to (file_path, idx_within_file), with optional per-category cap.
    """
    def __init__(
        self,
        split_dir: Path,
        per_category_limit: Optional[int] = None,
        image_size: int = 224,
        normalize: bool = True,
        seed: int = 42,
        drop_missing: bool = True,
    ):
        self.split_dir = Path(split_dir)
        self.per_category_limit = per_category_limit
        self.image_size = image_size
        self.normalize = normalize
        self.drop_missing = drop_missing
        self.rng = random.Random(seed)

        self.index: List[Tuple[str, int]] = []  # (h5_path, local_idx)
        self._build_index()

    def _build_index(self):
        cat_files = _list_category_h5s(self.split_dir)
        for h5p in cat_files:
            # Discover how many items are in the file
            with h5py.File(h5p, "r") as h5:
                N = len(h5["labels"])
                # Optionally drop missing (sizes == [0,0] or empty bytes)
                valid_indices = list(range(N))
                if self.drop_missing:
                    sizes = h5["sizes"][:]
                    # consider zero-height or zero-width as missing
                    valid_indices = [i for i in range(N) if sizes[i, 0] > 0 and sizes[i, 1] > 0]
                # Cap per category
                if self.per_category_limit is not None:
                    if len(valid_indices) > self.per_category_limit:
                        self.rng.shuffle(valid_indices)
                        valid_indices = valid_indices[: self.per_category_limit]
                # Extend global index
                self.index.extend((str(h5p), i) for i in valid_indices)

        # Stable but shuffled order across runs per seed (so different categories are mixed)
        self.rng.shuffle(self.index)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx: int):
        h5_path, local_idx = self.index[idx]
        cache = _get_worker_cache()
        h5 = cache.get(h5_path)

        # Read raw bytes + label
        raw = bytes(h5["images"][local_idx])
        label = int(h5["labels"][local_idx])

        # Decode -> RGB -> resize -> tensor
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img = _pil_resize_224(img, size=self.image_size)
        x = _to_tensor(img, normalize=self.normalize)

        return x, label


def _make_loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    pin_memory: bool,
    drop_last: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
    )


def load_nico_dg_loaders(
    out_dir: str = "../NICO_DG_h5/actual_data",
    batch_size: int = 64,
    per_category_limit: Optional[int] = 30,
    image_size: int = 224,
    normalize: bool = True,
    num_workers: int = 4,
    seed: int = 42,
    pin_memory: bool = True,
    drop_last: bool = False,
) -> Tuple[Dict[str, DataLoader], Dict[str, DataLoader]]:
    """
    Build train/test DataLoaders for each domain.

    Args:
        out_dir: Top-level directory that contains <domain>/{train,test}/<category>.h5 and category mapping files.
        batch_size: Batch size for each DataLoader.
        per_category_limit: If set, cap number of samples taken from each category H5.
        image_size: Final square size (default 224).
        normalize: If True, apply ImageNet mean/std normalization.
        num_workers: DataLoader workers.
        seed: Random seed used for sampling and shuffling within each domain dataset.
        pin_memory: Pin memory for faster host->GPU transfer.
        drop_last: Drop last incomplete batch.

    Returns:
        (train_loaders, test_loaders): two dicts mapping domain -> DataLoader
    """
    out_dir = Path(out_dir)
    domains = _list_domains(out_dir)

    train_loaders: Dict[str, DataLoader] = {}
    test_loaders: Dict[str, DataLoader] = {}

    for domain in domains:
        dom_root = out_dir / domain
        train_dir = dom_root / "train"
        test_dir  = dom_root / "test"

        if train_dir.exists():
            train_ds = NicoPerDomainDataset(
                split_dir=train_dir,
                per_category_limit=per_category_limit,
                image_size=image_size,
                normalize=normalize,
                seed=seed,
            )
            train_loaders[domain] = _make_loader(
                train_ds, batch_size=batch_size, num_workers=num_workers,
                shuffle=True, pin_memory=pin_memory, drop_last=drop_last
            )

        if test_dir.exists():
            test_ds = NicoPerDomainDataset(
                split_dir=test_dir,
                per_category_limit=per_category_limit,
                image_size=image_size,
                normalize=normalize,
                seed=seed,  # keep deterministic sampling if capped
            )
            test_loaders[domain] = _make_loader(
                test_ds, batch_size=batch_size, num_workers=num_workers,
                shuffle=False, pin_memory=pin_memory, drop_last=False
            )

    return train_loaders, test_loaders


# --- import NicoPerDomainDataset, _make_loader from earlier code ---

def load_generated_nico_dg_loaders(
    base_path: str="../NICO_DG_h5/",
    source: str = "oscar",   # "oscar" (generated) or "ddos_fl" (filtered)
    batch_size: int = 256,
    per_category_limit: Optional[int] = None,
    image_size: int = 224,
    normalize: bool = True,
    num_workers: int = 4,
    seed: int = 42,
    pin_memory: bool = True,
    drop_last: bool = False,
) -> Dict[str, DataLoader]:
    """
    Build DataLoaders for the generated image sets.

    Args:
        base_path: Path to the dataset root (the folder containing NICO_DG/).
        source: "oscar" → use NICO_DG_generated_h5
                "ddos_fl" → use NICO_DG_generated_filtered_h5
        batch_size: Batch size for DataLoaders.
        per_category_limit: Max images per category; None means all.
        image_size: Resize target (default 224).
        normalize: Apply ImageNet mean/std normalization.
        num_workers: Number of DataLoader workers.
        seed: Random seed for sampling/shuffling.
        pin_memory: Pin CPU memory for faster transfer.
        drop_last: Drop last incomplete batch.

    Returns:
        loaders: dict mapping domain -> DataLoader
    """
    base_path = Path(base_path).expanduser().resolve()

    if source == "oscar":
        root = base_path / "oscar"
    elif source == "ddosfl":
        root = base_path / "ddosfl"
    else:
        raise ValueError(f"Invalid source: {source}. Must be 'oscar' or 'ddosfl'.")

    if not root.is_dir():
        raise FileNotFoundError(f"Expected directory not found: {root}")

    domains = sorted([d.name for d in root.iterdir() if d.is_dir()])
    loaders: Dict[str, DataLoader] = {}

    for domain in domains:
        dom_dir = root / domain
        if not dom_dir.exists():
            continue
        ds = NicoPerDomainDataset(
            split_dir=dom_dir,  # here "split_dir" is actually just the domain folder
            per_category_limit=per_category_limit,
            image_size=image_size,
            normalize=normalize,
            seed=seed,
        )
        if len(ds) == 0:
            continue

        loaders[domain] = _make_loader(
            ds,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True,  # usually we train on generated images
            pin_memory=pin_memory,
            drop_last=drop_last,
        )

    return loaders



# Optional: clean up HDF5 handles when DataLoader workers exit
def _worker_cleanup():
    wi = get_worker_info()
    key = wi.id if wi is not None else -1
    cache = _WORKER_CACHES.get(key)
    if cache is not None:
        cache.close_all()
        _WORKER_CACHES.pop(key, None)
