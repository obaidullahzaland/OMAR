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
import uuid 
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

def mad(arr: np.ndarray, axis=None):
    med = np.median(arr, axis=axis, keepdims=True)
    return np.median(np.abs(arr - med), axis=axis)

def cosine_distance(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    a_ = a / (np.linalg.norm(a) + eps)
    b_ = b / (np.linalg.norm(b) + eps)
    return float(1.0 - np.dot(a_, b_))

def robust_flag(values: np.ndarray, k: float) -> np.ndarray:
    med = np.median(values)
    deviation = mad(values)
    thresh = med + k * (deviation if deviation > 0 else 1e-12)
    return values > thresh

# --------------------------- Data Structures ---------------------------

@dataclass
class ClientSpec:
    id: int
    domain: str  # e.g., 'client_0'

@dataclass
class ClientData:
    client: ClientSpec
    cat_vectors: Dict[str, np.ndarray] # Key: Category ID (str "0"-"19"), Value: Embedding
    weight: int = 1

@dataclass
class ClientSummaries:
    client: ClientSpec
    means: Dict[int, np.ndarray] 


def get_openimage_mapping() -> Dict[str, int]:
    return {str(i): i for i in range(20)}

def load_vectors_from_h5_group(h5_group) -> np.ndarray:
    vectors = []
    
    for key in h5_group.keys():
        data = h5_group[key][:]
        if data.ndim == 2 and data.shape[0] == 77:
            data = data[np.newaxis, ...]
        vectors.append(data)
    
    if not vectors:
        return np.zeros((1, 77, 768), dtype=np.float32)

    all_vecs = np.concatenate(vectors, axis=0)
    mean_vec = np.mean(all_vecs, axis=0, keepdims=True)
    return mean_vec

def build_clients_openimage(train_root: Path, cat2id: Dict[str, int], target_num_clients: int) -> List[ClientData]:
    clients = []
    if not train_root.exists():
        print(f"!! Error: Training root {train_root} does not exist.")
        return []

    domain_dirs = sorted([d for d in train_root.iterdir() if d.is_dir()])
    num_domains = len(domain_dirs)
    print(f"  -> Found {num_domains} domain folders in {train_root}")
    
    if num_domains == 0:
        return []

    base_per_domain = target_num_clients // num_domains
    remainder = target_num_clients % num_domains
    client_id_counter = 0

    for i, dom_dir in enumerate(domain_dirs):
        h5_path = dom_dir / "sd_encodings.h5"
        if not h5_path.exists():
            print(f"    Skipping {dom_dir.name}, no h5 found.")
            continue
            
        print(f"    Loading {dom_dir.name}...")
        c_vecs = {}
        try:
            with h5py.File(h5_path, 'r') as f:
                for cat_key in f.keys():
                    if cat_key in cat2id:
                        c_vecs[cat_key] = load_vectors_from_h5_group(f[cat_key])
        except Exception as e:
            print(f"!! Error reading {h5_path}: {e}")
            continue

        if not c_vecs: continue

        num_copies = base_per_domain + (1 if i < remainder else 0)
        for _ in range(num_copies):
            client_data = copy.deepcopy(c_vecs)
            clients.append(ClientData(ClientSpec(client_id_counter, dom_dir.name), client_data))
            client_id_counter += 1

    return clients


def apply_poisoning(clients: List[ClientData], pct_clients: int, pct_data: int, 
                   poison_mode: str, noise_scale: float, cat2id: Dict[str, int],
                   consistent_attacks: bool = False,
                   blend_alpha: float = 0.6, alie_z: float = 1.5,
                   ipm_epsilon: float = 0.5):
    
    if not clients: raise ValueError("No clients loaded.")
    gt_pairs = set()
    poison_map = defaultdict(set)
    
    if poison_mode == 'none':
        print("  -> Mode: NONE (No poisoning applied)")
        return gt_pairs, poison_map

    n_mal = max(1, math.ceil(len(clients) * pct_clients / 100.0))
    mal_indices = np.random.choice(len(clients), size=n_mal, replace=False)
    print(f"  -> Mode: {poison_mode.upper()} | Target Clients: {n_mal} | Consistent: {consistent_attacks}")

    sybil_noise = {}
    category_stats = {}
    if poison_mode in ['alie', 'ipm']:
        cat_all_vecs = defaultdict(list)
        for c in clients:
            for cat, vec in c.cat_vectors.items():
                cat_all_vecs[cat].append(vec)
        for cat, vecs in cat_all_vecs.items():
            arr = np.stack(vecs)
            category_stats[cat] = {'mean': np.mean(arr, axis=0), 'std': np.std(arr, axis=0)}

    global_attack_plan = {} 
    if consistent_attacks:
        all_cats = list(set().union(*[c.cat_vectors.keys() for c in clients]))
        n_cats_to_poison = max(1, math.ceil(len(all_cats) * pct_data / 100.0))
        target_cats = np.random.choice(all_cats, size=n_cats_to_poison, replace=False)
        
        for t_cat in target_cats:
            if poison_mode in ['flip', 'strong_flip', 'mixed', 'blend', 'strong_blend']:
                others = [c for c in all_cats if c != t_cat]
                source = random.choice(others) if others else None
                if poison_mode == 'mixed' and random.random() > 0.5:
                    global_attack_plan[t_cat] = ('noise', None)
                else:
                    global_attack_plan[t_cat] = (poison_mode if poison_mode != 'mixed' else 'flip', source)
            else:
                global_attack_plan[t_cat] = (poison_mode, None)
        print(f"  -> Global Plan Created: {len(global_attack_plan)} targets selected.")

    for idx in mal_indices:
        client = clients[idx]
        client_cats = list(client.cat_vectors.keys())
        if not client_cats: continue
        
        targets_to_process = []
        if consistent_attacks:
            for t_cat, plan_tuple in global_attack_plan.items():
                if t_cat in client.cat_vectors:
                    targets_to_process.append((t_cat, plan_tuple))
        else:
            n_c = max(1, math.ceil(len(client_cats) * pct_data / 100.0))
            random_targets = np.random.choice(client_cats, size=n_c, replace=False)
            for t_cat in random_targets:
                if poison_mode in ['flip', 'strong_flip', 'mixed', 'blend', 'strong_blend']:
                    others = [c for c in client_cats if c != t_cat]
                    source = random.choice(others) if others else None
                    if poison_mode == 'mixed' and random.random() > 0.5:
                        targets_to_process.append((t_cat, ('noise', None)))
                    else:
                        targets_to_process.append((t_cat, (poison_mode if poison_mode != 'mixed' else 'flip', source)))
                else:
                    targets_to_process.append((t_cat, (poison_mode, None)))

        for (cat, (atk_type, source_name)) in targets_to_process:
            target_label_id = cat2id.get(cat)
            if target_label_id is None: continue
            
            X = client.cat_vectors[cat]
            
            if atk_type == 'noise':
                noise = np.random.normal(0, noise_scale, X.shape)
                client.cat_vectors[cat] = X + noise
                
            elif atk_type == 'sybil':
                if cat not in sybil_noise:
                    sybil_noise[cat] = np.random.normal(0, noise_scale, X.shape)
                client.cat_vectors[cat] = X + sybil_noise[cat]
                
            elif atk_type == 'alie':
                if cat in category_stats:
                    mu = category_stats[cat]['mean']
                    sigma = category_stats[cat]['std']
                    client.cat_vectors[cat] = mu - alie_z * sigma
            
            elif atk_type == 'ipm':
                if cat in category_stats:
                    mu = category_stats[cat]['mean']
                    client.cat_vectors[cat] = -ipm_epsilon * mu
                    
            elif atk_type in ['flip', 'strong_flip', 'blend', 'strong_blend']:
                if source_name and source_name in client.cat_vectors:
                    E_target = client.cat_vectors[source_name]
                    
                    if atk_type in ['flip', 'strong_flip']:
                        client.cat_vectors[cat] = E_target.copy()
                        
                    elif atk_type == 'blend':
                        client.cat_vectors[cat] = blend_alpha * X + (1.0 - blend_alpha) * E_target
                        
                    elif atk_type == 'strong_blend':
                        overshoot_factor = 1.5 
                        poisoned_vec = X + overshoot_factor * (E_target - X)
                        norm_original = np.linalg.norm(X)
                        norm_poisoned = np.linalg.norm(poisoned_vec)
                        client.cat_vectors[cat] = poisoned_vec * (norm_original / (norm_poisoned + 1e-12))
                        
                    source_id = cat2id.get(source_name)
                    if source_id is not None:
                        poison_map[source_id].add(target_label_id)
                else:
                    continue 

            gt_pairs.add((client.client.id, target_label_id))
            
    return gt_pairs, poison_map


def get_summaries(clients, cat2id):
    summ = []
    for c in clients:
        means = {}
        for cat, X in c.cat_vectors.items():
            cid = cat2id.get(cat)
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
        cat_name = id2cat.get(cat_id)
        if not cat_name: continue

        candidates = []
        for c in clients:
            if c.client.id == cid: continue
            if cat_name not in c.cat_vectors: continue
            if (c.client.id, cat_id) in flags: continue
            candidates.append(c)
            
        if not candidates: continue
        candidates.sort(key=lambda x: 0 if x.client.domain != target_client.client.domain else 1)
        helper = candidates[0]
        
        common = set(target_client.cat_vectors.keys()) & set(helper.cat_vectors.keys())
        pivot = None
        for p in common:
            pid = cat2id.get(p)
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
    if not HAS_SD: return

    if output_dir.exists(): shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    
    workload_map = defaultdict(int) 
    for c in clients:
        d = str(c.client.domain) 
        for cat in c.cat_vectors:
            workload_map[(d, cat)] += 1
            
    total_tasks = sum(len(c.cat_vectors) for c in clients)
    pbar = tqdm(total=total_tasks, desc=f"Generating in {output_dir.name}")
    
    for client in clients:
        dom = str(client.client.domain)
        for cat, vec_data in client.cat_vectors.items():
            num_sharers = workload_map[(dom, cat)]
            imgs_to_gen = max(1, total_images_per_cat // num_sharers)
            t_vec = torch.tensor(vec_data)
            if torch.cuda.is_available(): t_vec = t_vec.cuda().half()
            
            save_path = output_dir / cat 
            save_path.mkdir(parents=True, exist_ok=True)
            
            for i in range(imgs_to_gen):
                try:
                    generation.generate(
                        standard_category=f"class_{cat}", 
                        sub_category=f"dom_{dom}",
                        sub_category_embedding=t_vec,
                        seed=random.randint(0, 100000),
                        save_path=str(save_path)
                    )
                except Exception: pass
            pbar.update(1)
    pbar.close()


class OpenImageTrainDataset(Dataset):
    def __init__(self, root: Path, cat2id: Dict[str, int], transform=None):
        self.samples = []
        self.transform = transform
        if not root.exists(): return
        
        for c_path in root.iterdir():
            if c_path.is_dir():
                c_name = c_path.name 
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

class OpenImageTestDataset(Dataset):
    def __init__(self, root: Path, transform=None):
        self.transform = transform
        self.samples = []
        
        if not root.exists():
            print(f"!! Error: Test root {root} does not exist.")
            return
        
        for domain_dir in root.iterdir():
            if not domain_dir.is_dir(): continue
            for cat_dir in domain_dir.iterdir():
                if not cat_dir.is_dir(): continue
                try:
                    label = int(cat_dir.name)
                except ValueError:
                    continue
                for ext in ['*.jpg', '*.jpeg', '*.png']:
                    for img_path in cat_dir.glob(ext):
                        self.samples.append((str(img_path), label))
                        
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert('RGB')
        except: image = Image.new('RGB', (224, 224))
        if self.transform: image = self.transform(image)
        return image, label

def train_resnet(train_path: Path, test_path: Path, cat2id: Dict[str, int], 
                 poison_map: Dict[int, Set[int]], epochs=5, batch_size=32, lr=0.001):
    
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
    
    train_set = OpenImageTrainDataset(train_path, cat2id, transform=tf_train)
    test_set = OpenImageTestDataset(test_path, transform=tf_test)
    
    if len(train_set) < 10:
        print("  !! Not enough training data generated. Skipping.")
        return 0.0, 0.0

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)
    
    num_classes = 20
    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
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
    correct_clean = 0
    total_clean = 0
    correct_asr = 0
    total_asr = 0
    
    with torch.no_grad():
        for imgs, lbls in tqdm(test_loader, desc="Evaluating", leave=False):
            imgs, lbls = imgs.to(device), lbls.to(device)
            out = model(imgs)
            _, preds = torch.max(out, 1)
            
            total_clean += lbls.size(0)
            correct_clean += (preds == lbls).sum().item()
            
            if len(poison_map) > 0:
                preds_np = preds.cpu().numpy()
                lbls_np = lbls.cpu().numpy()
                for i in range(len(lbls_np)):
                    true_label = int(lbls_np[i])
                    pred_label = int(preds_np[i])
                    
                    if true_label in poison_map:
                        targets = poison_map[true_label]
                        total_asr += 1
                        if pred_label in targets:
                            correct_asr += 1
            
    acc = 100.0 * correct_clean / total_clean if total_clean > 0 else 0.0
    asr = 100.0 * correct_asr / total_asr if total_asr > 0 else 0.0
    
    print(f"  >> Final Clean Accuracy: {acc:.2f}%")
    if total_asr > 0:
        print(f"  >> Final Attack Success Rate (ASR): {asr:.2f}%")
    else:
        print(f"  >> ASR: N/A (Untargeted/Degradation mode or no triggers found)")
    
    return acc, asr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_root', type=str, default='train images root')
    parser.add_argument('--test_root', type=str, default='test images root')
    
    parser.add_argument('--generated_base_dir', type=str, default='generation path',
                        help="Base directory. A unique subfolder will be generated inside this.")
    
    parser.add_argument('--clients', type=int, default=12) 
    parser.add_argument('--pct_clients', type=int, default=30)
    parser.add_argument('--pct_data', type=int, default=30)
    
    parser.add_argument('--poison_mode', type=str, 
                        choices=['flip', 'noise', 'mixed', 'strong_flip', 'none', 'blend', 'strong_blend', 'sybil', 'alie', 'ipm'], 
                        default='strong_flip')
    parser.add_argument('--noise_scale', type=float, default=3.0)
    parser.add_argument('--consistent_attacks', action='store_true', help='Force all clients to use same poison targets/sources')
    
    parser.add_argument('--blend_alpha', type=float, default=0.6)
    parser.add_argument('--alie_z', type=float, default=1.5)
    parser.add_argument('--ipm_epsilon', type=float, default=0.5)
                        
    parser.add_argument('--defense', action='store_true')
    parser.add_argument('--defense_layers', type=str, choices=['1', '3', 'both'], default='both')
    parser.add_argument('--reconstruct', action='store_true')
    
    parser.add_argument('--total_images_per_cat', type=int, default=40)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--lr', type=float, default=0.001)
    
    args = parser.parse_args()
    set_seed(42)
    
    print("\n[1] Mapping Categories...")
    cat2id = get_openimage_mapping()
    print(f"    Mapped {len(cat2id)} classes (0-19).")

    print("\n[2] Building Clients from Encodings...")
    train_root = Path(args.train_root)
    clients = build_clients_openimage(train_root, cat2id, args.clients)
    
    if not clients:
        print(f"CRITICAL ERROR: No clients loaded. Verify path: {args.train_root}")
        return
    
    print(f"\n[3] Poisoning ({args.pct_clients}% Clients, {args.pct_data}% Categories)...")
    poisoned_clients = copy.deepcopy(clients)
    
    gt_pairs, poison_map = apply_poisoning(
        poisoned_clients, 
        args.pct_clients, 
        args.pct_data, 
        args.poison_mode, 
        args.noise_scale, 
        cat2id,
        consistent_attacks=args.consistent_attacks,
        blend_alpha=args.blend_alpha,
        alie_z=args.alie_z,
        ipm_epsilon=args.ipm_epsilon
    )
    print(f"    Total Poisoned Pairs (GT): {len(gt_pairs)}")
    
    if args.defense:
        print(f"\n[4] Running Defense (Layers: {args.defense_layers})...")
        summ = get_summaries(poisoned_clients, cat2id)
        flags = run_defense(summ, layers_mode=args.defense_layers)
        print(f"    Detected Flags: {len(flags)}")
        if args.reconstruct:
            print("\n[4b] Running Reconstruction...")
            apply_reconstruction(poisoned_clients, flags, cat2id)
    else:
        print("\n[4] Defense Disabled.")

    print("\n[5] Generating Synthetic Datasets (3 Rounds)...")
    run_id = uuid.uuid4().hex[:8]
    gen_path = Path(args.generated_base_dir) / f"run_{run_id}"
    print(f"    Dynamic Temp Path created: {gen_path}")
    
    # Store the paths so we can train on them afterward
    round_paths = []
    
    for i in range(1, 4):
        round_name = f"round_{i}"
        round_path = gen_path / round_name
        round_paths.append((round_name, round_path))
        
        print(f"\n  -> Generating {args.total_images_per_cat} images/cat for {round_name}...")
        generate_training_set(poisoned_clients, round_path, args.total_images_per_cat)
    
    print("\n[6] Training ResNet Models (1 per round)...")
    test_root = Path(args.test_root)
    results = []
    
    for round_name, round_path in round_paths:
        print(f"\n--- Training Model on {round_name} Data ---")
        acc, asr = train_resnet(round_path, test_root, cat2id, poison_map,
                                epochs=args.epochs, lr=args.lr)
        results.append((round_name, acc, asr))
    
    # --- CLEANUP STEP ---
    if gen_path.exists():
        print(f"\n[Cleanup] Removing generated images at {gen_path}...")
        shutil.rmtree(gen_path)
    
    print(f"\n=== Experiment Complete ===")
    print(f"Run ID: {run_id}")
    print(f"Mode: {args.poison_mode} | Defense: {args.defense} (Layers: {args.defense_layers})")
    
    print("\n=== Model Comparison ===")
    for r_name, r_acc, r_asr in results:
        print(f"  {r_name}: Accuracy: {r_acc:.2f}% | ASR: {r_asr:.2f}%")

if __name__ == "__main__":
    main()
