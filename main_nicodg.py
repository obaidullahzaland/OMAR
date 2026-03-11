#!/usr/bin/env python3

from __future__ import annotations
import argparse
import os
import random
import math
import copy
import shutil
import time
import glob
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Set, DefaultDict, Optional
from collections import defaultdict
from tqdm import tqdm

import h5py
import numpy as np
import pandas as pd

# --- Framework Imports ---
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms, models
    from PIL import Image
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("!! Error: PyTorch is required for this script.")

try:
    import model.stable_diffusion.generation as generation
    HAS_SD = True
except ImportError:
    HAS_SD = False
    print("!! Warning: 'model.stable_diffusion.generation' not found. Mocking generation for testing.")

# --------------------------- Utility & Stats ---------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)

def norm_cat(s: str) -> str:
    return s.replace('_', ' ').lower().strip()

def mad(arr: np.ndarray, axis=None):
    med = np.median(arr, axis=axis, keepdims=True)
    return np.median(np.abs(arr - med), axis=axis)

def adapt_k(base_k: float, R: int) -> float:
    if R <= 0: return base_k
    val = base_k * math.sqrt(6.0 / max(R, 1))
    return float(min(3.5, max(2.0, val)))

def cosine_distance(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    a_ = a / (np.linalg.norm(a) + eps)
    b_ = b / (np.linalg.norm(b) + eps)
    return float(1.0 - np.dot(a_, b_))

def robust_flag(values: np.ndarray, k: float) -> np.ndarray:
    med = np.median(values)
    deviation = mad(values)
    thresh = med + k * (deviation if deviation > 0 else 1e-12)
    return values > thresh



@dataclass
class ClientSpec:
    id: int
    domain: str

@dataclass
class ClientData:
    client: ClientSpec
    cat_vectors: Dict[str, np.ndarray]
    weight: int = 1

@dataclass
class ClientSummaries:
    client: ClientSpec
    means: Dict[int, np.ndarray] 


def discover_files(enc_dir: Path) -> List[Tuple[str, str, Path]]:
    files = []
    if not enc_dir.exists(): 
        print(f"Error: Directory {enc_dir} does not exist.")
        return []
    for h5_file in enc_dir.glob('*.h5'):
        stem = h5_file.stem 
        if '_' not in stem: continue
        domain, category_raw = stem.split('_', 1)
        category = category_raw.replace('_', ' ')
        files.append((domain, category, h5_file))
    return files

def load_vectors(path: Path) -> np.ndarray:
    try:
        with h5py.File(path, 'r') as f:
            keys = list(f.keys())
            k = 'embeddings' if 'embeddings' in keys else keys[0]
            data = f[k][:]
        
        embeddings_tensor = torch.tensor(data, dtype=torch.float32)
        if embeddings_tensor.ndim == 2 and embeddings_tensor.shape[0] == 77:
            embeddings_tensor = embeddings_tensor.unsqueeze(0)
            
        mean_embeddings = torch.mean(embeddings_tensor, dim=0, keepdim=True)
        return mean_embeddings.numpy()
        
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return np.zeros((1, 77, 768), dtype=np.float32)

def build_clients(enc_dir: Path, cat2id: Dict[str, int], num_clients: int) -> List[ClientData]:
    files = discover_files(enc_dir)
    by_dom = defaultdict(dict)
    for d, c, p in files: by_dom[d][c] = p
    
    domains = sorted(by_dom.keys())
    if not domains: 
        print("No valid domains found.")
        return []
    
    clients = []
    cid = 0
    base = num_clients // len(domains)
    rem = num_clients % len(domains)
    
    for i, dom in enumerate(domains):
        count = base + (1 if i < rem else 0)
        for _ in range(count):
            c_vecs = {}
            for cat, p in by_dom[dom].items():
                c_vecs[cat] = load_vectors(p)
            clients.append(ClientData(ClientSpec(cid, dom), c_vecs))
            cid += 1
    return clients


# --- Modified apply_poisoning function to include domain-specific printing ---

def apply_poisoning(clients: List[ClientData], pct_clients: int, pct_data: int, 
                   poison_mode: str, noise_scale: float, cat2id: Dict[str, int],
                   blend_alpha: float = 0.6, alie_z: float = 1.5, ipm_epsilon: float = 0.5):
    if not clients: raise ValueError("No clients loaded.")
    gt_pairs = set()
    
    if poison_mode == 'none':
        print("  -> Mode: NONE (No poisoning applied)")
        return gt_pairs

    n_mal = max(1, math.ceil(len(clients) * pct_clients / 100.0))
    mal_indices = np.random.choice(len(clients), size=n_mal, replace=False)
    print(f"  -> Mode: {poison_mode.upper()} | Target Clients: {n_mal}")

    # --- Pre-computations for Coordinated Attacks ---
    sybil_noise = {}
    category_stats = {}
    
    if poison_mode in ['alie', 'ipm']:
        cat_all_vecs = defaultdict(list)
        for c in clients:
            for cat, vec in c.cat_vectors.items():
                cat_all_vecs[cat].append(vec)
        
        for cat, vecs in cat_all_vecs.items():
            arr = np.stack(vecs)
            category_stats[cat] = {
                'mean': np.mean(arr, axis=0),
                'std': np.std(arr, axis=0)
            }

    # --- Apply Attacks ---
    for idx in mal_indices:
        client = clients[idx]
        dom = client.client.domain
        cid_id = client.client.id
        cats = list(client.cat_vectors.keys())
        if not cats: continue
        
        n_cats = max(1, math.ceil(len(cats) * pct_data / 100.0))
        chosen_cats = np.random.choice(cats, size=n_cats, replace=False)
        
        for cat in chosen_cats:
            cid_val = cat2id.get(norm_cat(cat))
            if cid_val is None: continue
            
            X = client.cat_vectors[cat] 
            other_cats = [c for c in cats if c != cat]
            
            # 1. Concept Blending (Mixup)
            if poison_mode == 'blend':
                if other_cats:
                    tgt = random.choice(other_cats)
                    print(f"      [Poison] Client {cid_id} ({dom}): Blending '{cat}' with '{tgt}'")
                    E_target = client.cat_vectors[tgt]
                    client.cat_vectors[cat] = blend_alpha * X + (1.0 - blend_alpha) * E_target

            # 1b. STRONG Concept Blending
            elif poison_mode == 'strong_blend':
                if other_cats:
                    tgt = random.choice(other_cats)
                    print(f"      [Poison] Client {cid_id} ({dom}): Strong Blending '{cat}' with '{tgt}'")
                    E_target = client.cat_vectors[tgt]
                    overshoot_factor = 1.5 
                    poisoned_vec = X + overshoot_factor * (E_target - X)
                    norm_original = np.linalg.norm(X)
                    norm_poisoned = np.linalg.norm(poisoned_vec)
                    client.cat_vectors[cat] = poisoned_vec * (norm_original / (norm_poisoned + 1e-12))

            # 2. Distributed Sybil Attack
            elif poison_mode == 'sybil':
                if cat not in sybil_noise:
                    sybil_noise[cat] = np.random.normal(0, noise_scale, X.shape)
                client.cat_vectors[cat] = X + sybil_noise[cat]

            # 3. Stealthy Byzantine (ALIE)
            elif poison_mode == 'alie':
                if cat in category_stats:
                    mu = category_stats[cat]['mean']
                    sigma = category_stats[cat]['std']
                    client.cat_vectors[cat] = mu - alie_z * sigma

            # 4. [NEW - IPM] Inner Product Manipulation / Fall of Empires
            elif poison_mode == 'ipm':
                if cat in category_stats:
                    mu = category_stats[cat]['mean']
                    client.cat_vectors[cat] = -ipm_epsilon * mu

            # Original Logic 
            elif poison_mode in ['flip', 'strong_flip', 'mixed']:
                do_flip = True
                if poison_mode == 'mixed' and random.random() > 0.5:
                    do_flip = False
                
                if do_flip and other_cats:
                    tgt = random.choice(other_cats)
                    print(f"      [Poison] Client {cid_id} ({dom}): Flipping '{cat}' to '{tgt}'")
                    client.cat_vectors[cat] = client.cat_vectors[tgt].copy()
                elif not do_flip:
                     noise = np.random.normal(0, noise_scale, X.shape)
                     client.cat_vectors[cat] = X + noise
            
            elif poison_mode == 'noise':
                noise = np.random.normal(0, noise_scale, X.shape)
                client.cat_vectors[cat] = X + noise

            gt_pairs.add((cid_id, cid_val))
            
    return gt_pairs


def get_summaries(clients, cat2id):
    summ = []
    for c in clients:
        means = {}
        for cat, X in c.cat_vectors.items():
            cid = cat2id.get(norm_cat(cat))
            if cid is None: continue
            means[cid] = X.flatten() 
        summ.append(ClientSummaries(c.client, means))
    return summ

def run_defense(summaries, layers_mode='both', eps=1e-8, k1=3.5, knn_k=4, percentile=0.95):
    flags = set()
    by_cat = defaultdict(list)
    for s in summaries:
        for c, mu in s.means.items(): by_cat[c].append((s.client.id, mu))
        
    for c, items in by_cat.items():
        if len(items) < 3: continue
        ids = [x[0] for x in items]
        mus = np.stack([x[1] for x in items]) 
        mus_norm = l2_normalize(mus, eps=eps)
        num_items = len(items)
        
        f1 = np.zeros(num_items, dtype=bool)
        f3 = np.zeros(num_items, dtype=bool)
        
        if layers_mode in ['1', 'both']:
            mu_glob = np.median(mus_norm, axis=0)
            dists = np.array([cosine_distance(m, mu_glob) for m in mus_norm])
            f1 = robust_flag(dists, k1)
        
        if layers_mode in ['3', 'both']:
            sims = mus_norm @ mus_norm.T
            D = 1.0 - sims
            knn_scores = []
            for i in range(len(items)):
                row = np.delete(D[i], i)
                row.sort()
                knn_scores.append(np.sum(row[:knn_k]))
            thr = np.quantile(knn_scores, percentile)
            f3 = np.array(knn_scores) > thr
        
        for i, idx in enumerate(ids):
            if f1[i] or f3[i]:
                flags.add((idx, c))
    return flags

def apply_reconstruction(clients, flags, cat2id):
    id2cat = {v: k for k, v in cat2id.items()}
    client_map = {c.client.id: c for c in clients}
    count = 0
    print(f"  -> Attempting reconstruction for {len(flags)} flagged pairs...")
    for (cid, cat_id) in flags:
        target_client = client_map[cid]
        cat_name = id2cat[cat_id]
        candidates = []
        for c in clients:
            if c.client.id == cid: continue
            if cat_name not in c.cat_vectors: continue
            if (c.client.id, cat_id) in flags: continue
            candidates.append(c)
        if not candidates: continue
        candidates.sort(key=lambda x: 0 if x.client.domain == target_client.client.domain else 1)
        helper = candidates[0]
        
        common = set(target_client.cat_vectors.keys()) & set(helper.cat_vectors.keys())
        pivot = None
        for p in common:
            pid = cat2id.get(norm_cat(p))
            if pid != cat_id and (cid, pid) not in flags and (helper.client.id, pid) not in flags:
                pivot = p
                break
        new_vec = None
        if pivot:
            v_ri = target_client.cat_vectors[pivot]
            v_cj = helper.cat_vectors[cat_name]
            v_rj = helper.cat_vectors[pivot]
            new_vec = v_ri + (v_cj - v_rj)
        elif helper.client.domain == target_client.client.domain:
            new_vec = helper.cat_vectors[cat_name]
        if new_vec is not None:
            target_client.cat_vectors[cat_name] = new_vec
            count += 1
    print(f"  -> Successfully reconstructed {count} pairs.")


def generate_training_set(clients: List[ClientData], output_dir: Path, total_images_per_cat: int):
    if output_dir.exists() and any(output_dir.iterdir()):
        print(f"\n[Generation] Directory {output_dir} exists and is not empty. Skipping generation.")
        return

    if not HAS_SD:
        print("!! SD module missing. Skipping generation.")
        return

    if output_dir.exists(): shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    
    print(f"\n[Generation] Generating synthetic training data in {output_dir}...")
    
    workload_map = defaultdict(int)
    for c in clients:
        d = c.client.domain
        for cat in c.cat_vectors:
            workload_map[(d, cat)] += 1
            
    total_tasks = sum(len(c.cat_vectors) for c in clients)
    pbar = tqdm(total=total_tasks)
    
    for client in clients:
        dom = client.client.domain
        for cat, vec_data in client.cat_vectors.items():
            num_sharers = workload_map[(dom, cat)]
            imgs_to_gen = max(1, total_images_per_cat // num_sharers)

            t_vec = torch.tensor(vec_data)
            if torch.cuda.is_available(): t_vec = t_vec.cuda().half()
            
            save_path = output_dir / dom / cat
            save_path.mkdir(parents=True, exist_ok=True)
            
            for i in range(imgs_to_gen):
                try:
                    generation.generate(
                        standard_category=dom,
                        sub_category=cat,
                        sub_category_embedding=t_vec,
                        seed=random.randint(0, 100000),
                        save_path=str(save_path)
                    )
                except Exception as e:
                    pass
            pbar.update(1)
    pbar.close()


class NICOTrainDataset(Dataset):
    def __init__(self, root: Path, cat2id: Dict[str, int], transform=None):
        self.samples = []
        self.transform = transform
        if not root.exists(): return
        for d_path in root.iterdir():
            if d_path.is_dir():
                for c_path in d_path.iterdir():
                    if c_path.is_dir():
                        c_name = norm_cat(c_path.name)
                        label = cat2id.get(c_name)
                        if label is not None:
                            for ext in ['*.png', '*.jpg', '*.jpeg']:
                                for p in c_path.glob(ext):
                                    self.samples.append((str(p), label))
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert('RGB')
            if self.transform: img = self.transform(img)
            return img, label
        except: return torch.zeros(3,224,224), label

class NICOH5TestDataset(Dataset):
    def __init__(self, h5_root_base, domains, transform=None):
        self.h5_root_base = h5_root_base
        self.domains = domains
        self.transform = transform
        self.samples = [] 
        self._scan_h5_files()

    def _scan_h5_files(self):
        base_str = str(self.h5_root_base)
        for domain in self.domains:
            test_dir = os.path.join(base_str, domain, "test")
            if not os.path.exists(test_dir):
                test_dir = os.path.join(base_str, domain)
            if not os.path.exists(test_dir):
                continue

            h5_files = glob.glob(os.path.join(test_dir, "*.h5"))
            if not h5_files: continue
                
            for fpath in h5_files:
                try:
                    with h5py.File(fpath, 'r') as hf:
                        if 'images' not in hf or 'labels' not in hf: continue
                        imgs = hf['images'][:]
                        lbls = hf['labels'][:]
                        if len(imgs) != len(lbls): continue
                        
                        for i in range(len(imgs)):
                            self.samples.append({
                                'image_data': imgs[i],
                                'label': int(lbls[i]),
                                'source': fpath
                            })
                except Exception as e: pass

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img_data = item['image_data']
        label = item['label']

        try:
            if isinstance(img_data, (bytes, np.bytes_)):
                image = Image.open(io.BytesIO(img_data)).convert('RGB')
            elif isinstance(img_data, np.ndarray):
                if img_data.ndim == 1: 
                     image = Image.open(io.BytesIO(img_data)).convert('RGB')
                else:
                     image = Image.fromarray(img_data.astype('uint8')).convert('RGB')
            else:
                image = Image.new('RGB', (224, 224))
        except Exception as e:
            image = Image.new('RGB', (224, 224))

        if self.transform: image = self.transform(image)
        return image, label

def train_resnet(train_path: Path, test_path: Path, cat2id: Dict[str, int], domains: List[str], epochs=5, batch_size=32, lr=0.001):
    print(f"\n[ResNet] Training on {train_path} -> Testing on {test_path} (H5)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    tf_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    tf_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_set = NICOTrainDataset(train_path, cat2id, transform=tf_train)
    test_set = NICOH5TestDataset(test_path, domains, transform=tf_test)
    
    if len(train_set) < 10:
        print("  !! Not enough training data generated. Skipping.")
        return 0.0

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)
    
    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, len(cat2id))
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    
    model.train()
    for epoch in range(epochs):
        for imgs, lbls in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, lbls in tqdm(test_loader, desc="Evaluating"):
            imgs, lbls = imgs.to(device), lbls.to(device)
            out = model(imgs)
            _, preds = torch.max(out, 1)
            total += lbls.size(0)
            correct += (preds == lbls).sum().item()
            
    acc = 100.0 * correct / total if total > 0 else 0.0
    print(f"  >> Final Accuracy on Real Data: {acc:.2f}%")
    return acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--enc_dir', type=str, default='path to encodings')
    parser.add_argument('--cat_csv', type=str, default='path to category mapping csv')
    parser.add_argument('--real_images_dir', type=str, default='path to real images')
    parser.add_argument('--generated_dir', type=str, default='genaration path')
    
    parser.add_argument('--clients', type=int, default=12)
    parser.add_argument('--pct_clients', type=int, default=30)
    parser.add_argument('--pct_data', type=int, default=60)
    
    # [NEW - IPM] Added 'ipm' to choices
    parser.add_argument('--poison_mode', type=str, 
                        choices=['flip', 'noise', 'mixed', 'strong_flip', 'none', 'blend', 'sybil', 'alie', 'strong_blend', 'ipm'], 
                        default='strong_flip')

    parser.add_argument('--blend_alpha', type=float, default=0.6)
    parser.add_argument('--alie_z', type=float, default=1.5)
    # [NEW - IPM] Added IPM scaling parameter
    parser.add_argument('--ipm_epsilon', type=float, default=0.5, 
                        help="Scaling factor for IPM (Fall of Empires) attack.")
    parser.add_argument('--noise_scale', type=float, default=3.0)
    
    parser.add_argument('--defense', action='store_true')
    parser.add_argument('--defense_layers', type=str, choices=['1', '3', 'both'], default='both')
    parser.add_argument('--reconstruct', action='store_true')
    
    parser.add_argument('--total_images_per_cat', type=int, default=40)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--lr', type=float, default=0.001)
    
    args = parser.parse_args()
    set_seed(42)
    
    print("\n[1] Loading Data...")
    cat_df = pd.read_csv(args.cat_csv)
    cat2id = {norm_cat(r['category']): int(r['id']) for _, r in cat_df.iterrows()}
    
    clients = build_clients(Path(args.enc_dir), cat2id, args.clients)
    
    if not clients:
        print(f"CRITICAL ERROR: No clients loaded. Verify path: {args.enc_dir}")
        return
    
    unique_domains = list(set(c.client.domain for c in clients))
    
    print(f"\n[2] Poisoning ({args.pct_clients}% Clients, {args.pct_data}% Categories)...")
    poisoned_clients = copy.deepcopy(clients)
    
    # [NEW - IPM] Pass ipm_epsilon to apply_poisoning
    gt_pairs = apply_poisoning(poisoned_clients, args.pct_clients, args.pct_data, 
                           args.poison_mode, args.noise_scale, cat2id,
                           args.blend_alpha, args.alie_z, args.ipm_epsilon)
    print(f"    Total Poisoned Pairs (GT): {len(gt_pairs)}")
    
    if args.defense:
        print(f"\n[3] Running Defense (Layers: {args.defense_layers})...")
        summ = get_summaries(poisoned_clients, cat2id)
        flags = run_defense(summ, layers_mode=args.defense_layers)
        print(f"    Detected Flags: {len(flags)}")
        if args.reconstruct:
            print("\n[3b] Running Reconstruction...")
            apply_reconstruction(poisoned_clients, flags, cat2id)
    else:
        print("\n[3] Defense Disabled.")

    print("\n[4] Generating Synthetic Dataset...")
    gen_path = Path(args.generated_dir)
    generate_training_set(poisoned_clients, gen_path, args.total_images_per_cat)
    
    print("\n[5] Training ResNet...")
    acc = train_resnet(gen_path, Path(args.real_images_dir), cat2id, unique_domains,
                       epochs=args.epochs, lr=args.lr)
    
    if gen_path.exists():
        print(f"\n[Cleanup] Removing generated images at {gen_path}...")
        shutil.rmtree(gen_path)
    print(f"\n=== Experiment Complete ===")
    print(f"Mode: {args.poison_mode} | Defense: {args.defense} (Layers: {args.defense_layers}) | Reconstruct: {args.reconstruct}")
    print(f"Accuracy: {acc:.2f}%")

if __name__ == "__main__":
    main()
