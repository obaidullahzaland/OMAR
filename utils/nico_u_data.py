# nico_utils.py
from pathlib import Path
from typing import Dict, Tuple
from io import BytesIO

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image


class NicoH5Dataset(Dataset):
    """Dataset for a single HDF5 file."""
    def __init__(self, h5_path: Path, transform=None):
        self.h5_path = Path(h5_path)
        self.transform = transform
        self._h5 = None
        with h5py.File(self.h5_path, "r") as f:
            self._length = f["labels"].shape[0]

    def __len__(self):
        return self._length

    def _ensure_open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r", swmr=True)

    def __getitem__(self, idx):
        self._ensure_open()
        h5 = self._h5

        raw = h5["images"][idx]
        label = int(h5["labels"][idx])  # <-- this is the category/class

        if raw.size == 0:
            img = Image.new("RGB", (224, 224))
        else:
            img = Image.open(BytesIO(memoryview(raw).tobytes())).convert("RGB")

        if self.transform:
            img = self.transform(img)
        else:
            arr = np.asarray(img, dtype=np.uint8)
            arr = np.transpose(arr, (2, 0, 1))
            img = torch.from_numpy(arr).float() / 255.0

        return img, label


def _discover_h5(out_dir: Path) -> Dict[str, Dict[str, Path]]:
    """
    Returns:
      by_domain[domain_name][split] = h5_path
    Keeps only domains that have BOTH train & test.
    """
    by_domain: Dict[str, Dict[str, Path]] = {}
    for p in out_dir.rglob("*.h5"):
        stem = p.stem
        if stem.endswith("_train"):
            dom, split = stem[:-6], "train"
        elif stem.endswith("_test"):
            dom, split = stem[:-5], "test"
        else:
            continue
        by_domain.setdefault(dom, {})[split] = p

    return {d: s for d, s in by_domain.items() if "train" in s and "test" in s}


def _make_loader(h5_path: Path, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    ds = NicoH5Dataset(h5_path)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True)


def load_nico_unique_loaders(out_dir: str = "../NICO_Unique_h5",
                      batch_size: int = 256,
                      num_workers: int = 4,
                      seed: int = 42) -> Tuple[Dict[str, DataLoader], Dict[str, DataLoader]]:
    """
    Returns flat dicts:
      train_loaders['client_k'] -> DataLoader
      test_loaders ['client_k'] -> DataLoader

    - Randomly assigns up to 6 distinct domains (from all categories) to clients.
    - Each DataLoader yields (image, label) where label = category/class.
    """
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)

    by_domain = _discover_h5(out_dir)
    dom_names = list(by_domain.keys())
    rng.shuffle(dom_names)

    chosen = dom_names[:6]  # up to 6 domains -> 6 clients
    train_loaders, test_loaders = {}, {}

    for i, dom in enumerate(chosen, start=1):
        cname = f"client_{i}"
        splits = by_domain[dom]
        train_loaders[cname] = _make_loader(splits["train"], batch_size, num_workers, shuffle=True)
        test_loaders[cname]  = _make_loader(splits["test"],  batch_size, num_workers, shuffle=False)

    return train_loaders, test_loaders

# nico_generated_loaders.py
from pathlib import Path
from typing import Dict, List
from io import BytesIO
import random

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image


class NicoGeneratedDataset(Dataset):
    def __init__(self, h5_path: Path, transform=None):
        self.h5_path = Path(h5_path)
        self.transform = transform
        self._h5 = None
        with h5py.File(self.h5_path, "r") as f:
            self._length = f["labels"].shape[0]

    def __len__(self):
        return self._length

    def _ensure_open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r", swmr=True)

    def __getitem__(self, idx):
        self._ensure_open()
        h5 = self._h5
        raw = h5["images"][idx]
        label = int(h5["labels"][idx])

        if raw.size == 0:
            img = Image.new("RGB", (224, 224))
        else:
            img = Image.open(BytesIO(memoryview(raw).tobytes())).convert("RGB")

        if self.transform:
            img = self.transform(img)
        else:
            arr = np.asarray(img, dtype=np.uint8)
            arr = np.transpose(arr, (2, 0, 1))
            img = torch.from_numpy(arr).float() / 255.0

        return img, label


def load_generated_loaders(
    base_path: str="/media/ozaland/T7",
    batch_size: int = 64,
    num_workers: int = 4,
    source = "ddosfl",
    seed: int = 42,
    num_clients: int = 6,
    shuffle: bool = True,
) -> Dict[str, List[DataLoader]]:
    """
    Build per-client loaders.

    - Each category has multiple domain h5 files.
    - For every category, randomly assign one domain to each client.
    - Thus, each client ends up with ALL categories, but only one domain per category.

    Returns:
        loaders['client_k'] -> list of DataLoaders (one per category)
    """
    if source == "oscar":
        root = Path(base_path) / "NICO_Generated_h5" / "oscar"
    else:
        root = Path(base_path) / "NICO_Unique_h5" / "ddosfl"
    if not root.is_dir():
        raise RuntimeError(f"Not found: {root}")

    random.seed(seed)

    # Gather domains per category
    cat2h5 = {}
    for cat_dir in sorted(root.iterdir()):
        if cat_dir.name.endswith("bus") or cat_dir.name.endswith("gun") or cat_dir.name.endswith("shrimp"):
            continue
        if cat_dir.is_dir():
            h5s = sorted(cat_dir.glob("*.h5"))
            if h5s:
                cat2h5[cat_dir.name] = h5s

    if not cat2h5:
        raise RuntimeError(f"No h5 files found under {root}")

    # Prepare client mapping
    loaders: Dict[str, List[DataLoader]] = {f"client_{i}": [] for i in range(1, num_clients + 1)}

    for cat, h5_files in cat2h5.items():
        if len(h5_files) < num_clients:
            raise RuntimeError(
                f"Category '{cat}' has only {len(h5_files)} domains, need at least {num_clients}"
            )

        chosen = random.sample(h5_files, num_clients)  # one per client

        for i, h5p in enumerate(chosen, start=1):
            ds = NicoGeneratedDataset(h5p)
            loader = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=False,
            )
            loaders[f"client_{i}"].append(loader)
            print(f"[INFO] Assigned {h5p.name} from category {cat} -> client_{i}")

    return loaders


load_generated_loaders()