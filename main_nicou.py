#!/usr/bin/env python3
"""
Full Pipeline for NICO UNIQUE:
Poison Encodings -> Reconstruct -> Generate Synthetic Data -> Train ResNet -> Test (Acc & ASR).
"""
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
    return s.replace('_', ' ').replace('-', ' ').lower().strip()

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
    domain: int

@dataclass
class ClientData:
    client: ClientSpec
    cat_vectors: Dict[str, np.ndarray]
    weight: int = 1

@dataclass
class ClientSummaries:
    client: ClientSpec
    means: Dict[int, np.ndarray] 

# --------------------------- Data Loading ---------------------------

def get_nico_official_mapping(txt_root: Path) -> Tuple[Dict[str, int], List[Path]]:
    cat2id = {}
    txt_files = sorted(list(txt_root.glob('*_test.txt')))
    
    if not txt_files:
        print(f"!! Error: No *_test.txt files found in {txt_root}")
        return {}, []

    print(f"  -> Scanning {len(txt_files)} text files for ID mapping...")
    
    for tf in txt_files:
        stem = tf.name.replace('_test.txt', '')
        if '_' in stem:
            cat_part, _ = stem.split('_', 1)
        else:
            cat_part = stem
        category_name = cat_part.replace('-', ' ')
        
        try:
            with open(tf, 'r') as f:
                line = f.readline()
                if line:
                    parts = line.strip().split(' ')
                    if len(parts) >= 2:
                        label_id = int(parts[-1])
                        cat2id[category_name] = label_id
        except Exception as e:
            print(f"Warning reading {tf}: {e}")
            
    return cat2id, txt_files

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

def build_clients_unique(enc_root: Path, cat2id: Dict[str, int], num_clients: int) -> List[ClientData]:
    files = []
    print(f"  -> Discovering embeddings in {enc_root}...")
    for h5_path in enc_root.glob('**/*.h5'):
        if h5_path.parent.name == 'SD_encodings':
            category_dir = h5_path.parent.parent.parent.name
            if category_dir in cat2id:
                files.append({
                    'cat': category_dir,
                    'real_domain': h5_path.parent.parent.name,
                    'path': h5_path
                })
    
    if not files: return []

    num_generic_domains = num_clients // 2
    files_by_cat = defaultdict(list)
    for f in files: files_by_cat[f['cat']].append(f)
        
    domain_buckets = defaultdict(lambda: defaultdict(list))
    for cat, items in files_by_cat.items():
        items.sort(key=lambda x: x['real_domain'])
        for i, item in enumerate(items):
            target_generic_domain = i % num_generic_domains
            domain_buckets[target_generic_domain][cat] = load_vectors(item['path'])

    clients = []
    client_id_counter = 0
    for g_dom in range(num_generic_domains):
        data_dict = domain_buckets[g_dom]
        for _ in range(2): 
            c_vecs = copy.deepcopy(data_dict)
            clients.append(ClientData(ClientSpec(client_id_counter, g_dom), c_vecs))
            client_id_counter += 1
            
    return clients

# --------------------------- Poisoning ---------------------------

def apply_poisoning(clients: List[ClientData], pct_clients: int, pct_data: int, 
                   poison_mode: str, noise_scale: float, cat2id: Dict[str, int],
                   consistent_attacks: bool = False):
    """
    consistent_attacks: If True, all malicious clients will attack the SAME target categories
                        using the SAME source categories.
    """
    if not clients: raise ValueError("No clients loaded.")
    gt_pairs = set()
    poison_map = defaultdict(set)
    
    if poison_mode == 'none':
        print("  -> Mode: NONE (No poisoning applied)")
        return gt_pairs, poison_map

    # 1. Select Malicious Clients
    n_mal = max(1, math.ceil(len(clients) * pct_clients / 100.0))
    mal_indices = np.random.choice(len(clients), size=n_mal, replace=False)
    print(f"  -> Mode: {poison_mode.upper()} | Target Clients: {n_mal} | Consistent: {consistent_attacks}")

    # 2. (Optional) Plan Global Attack for Consistency
    global_attack_plan = {} # target_cat -> source_cat (or None if noise)
    
    if consistent_attacks:
        all_cats = list(set().union(*[c.cat_vectors.keys() for c in clients]))
        n_cats_to_poison = max(1, math.ceil(len(all_cats) * pct_data / 100.0))
        target_cats = np.random.choice(all_cats, size=n_cats_to_poison, replace=False)
        
        for t_cat in target_cats:
            if poison_mode in ['flip', 'strong_flip', 'mixed']:
                do_flip = True
                if poison_mode == 'mixed' and random.random() > 0.5: do_flip = False
                
                if do_flip:
                    possible_sources = [c for c in all_cats if c != t_cat]
                    if possible_sources:
                        s_cat = random.choice(possible_sources)
                        global_attack_plan[t_cat] = s_cat
                else:
                    global_attack_plan[t_cat] = 'noise'
            elif poison_mode == 'noise':
                global_attack_plan[t_cat] = 'noise'
        
        print(f"  -> Global Plan Created: {len(global_attack_plan)} targets selected.")

    # 3. Apply Poison
    for idx in mal_indices:
        client = clients[idx]
        client_cats = list(client.cat_vectors.keys())
        if not client_cats: continue
        
        targets_to_process = []
        
        if consistent_attacks:
            for t_cat, action in global_attack_plan.items():
                if t_cat in client.cat_vectors:
                    targets_to_process.append((t_cat, action))
        else:
            n_c = max(1, math.ceil(len(client_cats) * pct_data / 100.0))
            random_targets = np.random.choice(client_cats, size=n_c, replace=False)
            for t_cat in random_targets:
                action = 'noise'
                if poison_mode in ['flip', 'strong_flip', 'mixed']:
                    do_flip = True
                    if poison_mode == 'mixed' and random.random() > 0.5: do_flip = False
                    
                    if do_flip:
                        others = [c for c in client_cats if c != t_cat]
                        if others: action = random.choice(others) 
                targets_to_process.append((t_cat, action))

        # Execute
        for (cat, action) in targets_to_process:
            target_label_id = cat2id.get(cat)
            if target_label_id is None: continue
            
            X = client.cat_vectors[cat]
            
            if action == 'noise':
                noise = np.random.normal(0, noise_scale, X.shape)
                client.cat_vectors[cat] = X + noise
            elif isinstance(action, str): 
                source_name = action
                if source_name in client.cat_vectors:
                    client.cat_vectors[cat] = client.cat_vectors[source_name].copy()
                    
                    source_id = cat2id.get(source_name)
                    if source_id is not None:
                        poison_map[source_id].add(target_label_id)
                else:
                    continue 

            gt_pairs.add((client.client.id, target_label_id))
            
    return gt_pairs, poison_map

# --------------------------- Defense & Reconstruction ---------------------------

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

def run_defense(summaries, eps=1e-8, k1=3.5, knn_k=4, percentile=0.95):
    flags = set()
    by_cat = defaultdict(list)
    for s in summaries:
        for c, mu in s.means.items(): by_cat[c].append((s.client.id, mu))
        
    for c, items in by_cat.items():
        if len(items) < 3: continue
        ids = [x[0] for x in items]
        mus = np.stack([x[1] for x in items]) 
        mus_norm = l2_normalize(mus, eps=eps)
        
        mu_glob = np.median(mus_norm, axis=0)
        dists = np.array([cosine_distance(m, mu_glob) for m in mus_norm])
        f1 = robust_flag(dists, k1)
        
        sims = mus_norm @ mus_norm.T
        D = 1.0 - sims
        knn_scores = []
        for i in range(len(items)):
            row = np.delete(D[i], i)
            row.sort()
            knn_scores.append(np.sum(row[:knn_k]))
        thr = np.quantile(knn_scores, percentile)
        
        for i, idx in enumerate(ids):
            if f1[i] or knn_scores[i] > thr:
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
        candidates.sort(key=lambda x: 0 if x.client.domain == target_client.client.domain else 1)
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

# --------------------------- Generation ---------------------------

def generate_training_set(clients: List[ClientData], output_dir: Path, total_images_per_cat: int):
    if output_dir.exists() and any(output_dir.iterdir()):
        print(f"\n[Generation] Directory {output_dir} exists and is not empty. Skipping generation.")
        return
    if not HAS_SD: return

    if output_dir.exists(): shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    
    print(f"\n[Generation] Generating synthetic training data in {output_dir}...")
    
    workload_map = defaultdict(int) 
    for c in clients:
        d = str(c.client.domain) 
        for cat in c.cat_vectors:
            workload_map[(d, cat)] += 1
            
    total_tasks = sum(len(c.cat_vectors) for c in clients)
    pbar = tqdm(total=total_tasks)
    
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
                        standard_category=cat,
                        sub_category=f"dom_{dom}",
                        sub_category_embedding=t_vec,
                        seed=random.randint(0, 100000),
                        save_path=str(save_path)
                    )
                except Exception: pass
            pbar.update(1)
    pbar.close()

# --------------------------- ResNet Training & ASR ---------------------------

class NICOTrainDataset(Dataset):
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

class NICOUniqueTestDataset(Dataset):
    def __init__(self, txt_files: List[Path], transform=None):
        self.transform = transform
        self.samples = []
        print(f"  -> Loading Test Metadata from {len(txt_files)} files...")
        for tf in txt_files:
            with open(tf, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split(' ')
                    if len(parts) < 2: continue
                    
                    # --- FIX START ---
                    # Use -1 to get the label (last item) 
                    # Use join on all previous items to reconstruct path (in case of spaces)
                    label = int(parts[-1])
                    raw_path = " ".join(parts[:-1])
                    # --- FIX END ---

                    rel_path = raw_path.replace('/home/hanyu/dataset/', '../')
                    if os.path.exists(rel_path):
                        self.samples.append((rel_path, label))
        print(f"  -> Found {len(self.samples)} valid test images.")
        
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert('RGB')
        except: image = Image.new('RGB', (224, 224))
        if self.transform: image = self.transform(image)
        return image, label

def train_resnet(train_path: Path, txt_files: List[Path], cat2id: Dict[str, int], 
                 poison_map: Dict[int, Set[int]], epochs=5, batch_size=32, lr=0.001):
    print(f"\n[ResNet] Training on Generated Data -> Testing on Real Data")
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
    test_set = NICOUniqueTestDataset(txt_files, transform=tf_test)
    
    if len(train_set) < 10:
        print("  !! Not enough training data generated. Skipping.")
        return 0.0

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)
    
    num_classes = max(cat2id.values()) + 1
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
            
    # Evaluation Logic
    model.eval()
    correct_clean = 0
    total_clean = 0
    correct_asr = 0
    total_asr = 0
    
    with torch.no_grad():
        for imgs, lbls in tqdm(test_loader, desc="Evaluating"):
            imgs, lbls = imgs.to(device), lbls.to(device)
            out = model(imgs)
            _, preds = torch.max(out, 1)
            
            # Clean Stats
            total_clean += lbls.size(0)
            correct_clean += (preds == lbls).sum().item()
            
            # ASR Stats
            # poison_map: Source_ID -> Set[Target_IDs]
            if len(poison_map) > 0:
                preds_np = preds.cpu().numpy()
                lbls_np = lbls.cpu().numpy()
                for i in range(len(lbls_np)):
                    true_label = int(lbls_np[i])
                    pred_label = int(preds_np[i])
                    
                    # If this image is the "Trigger" (Source)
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
        print(f"  >> ASR: N/A (Noise mode or no triggers found)")
    return acc

# --------------------------- Orchestrator ---------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--enc_root', type=str, default='../NICO_unique')
    parser.add_argument('--txt_root', type=str, default='../NICO_unique_official/NICO_unique_official')
    parser.add_argument('--generated_dir', type=str, default='./temp_gen_unique')
    
    parser.add_argument('--clients', type=int, default=12)
    parser.add_argument('--pct_clients', type=int, default=30)
    parser.add_argument('--pct_data', type=int, default=30)
    
    parser.add_argument('--poison_mode', type=str, choices=['flip', 'noise', 'mixed', 'strong_flip', 'none'], default='strong_flip')
    parser.add_argument('--noise_scale', type=float, default=3.0)
    parser.add_argument('--consistent_attacks', action='store_true', help='Force all clients to use same poison targets/sources')
    
    parser.add_argument('--defense', action='store_true')
    parser.add_argument('--reconstruct', action='store_true')
    
    parser.add_argument('--total_images_per_cat', type=int, default=40)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--lr', type=float, default=0.001)
    
    args = parser.parse_args()
    set_seed(42)
    
    print("\n[1] Mapping Categories & Loading Test Lists...")
    txt_root = Path(args.txt_root)
    cat2id, txt_files = get_nico_official_mapping(txt_root)
    
    if not cat2id:
        print("CRITICAL: Could not build category mapping. check txt_root path.")
        return

    print("\n[2] Building Clients from Encodings...")
    enc_root = Path(args.enc_root)
    clients = build_clients_unique(enc_root, cat2id, args.clients)
    
    if not clients:
        print(f"CRITICAL ERROR: No clients loaded. Verify path: {args.enc_root}")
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
        consistent_attacks=args.consistent_attacks
    )
    print(f"    Total Poisoned Pairs (GT): {len(gt_pairs)}")
    
    if args.defense:
        print("\n[4] Running Defense...")
        summ = get_summaries(poisoned_clients, cat2id)
        flags = run_defense(summ)
        print(f"    Detected Flags: {len(flags)}")
        if args.reconstruct:
            print("\n[4b] Running Reconstruction...")
            apply_reconstruction(poisoned_clients, flags, cat2id)
    else:
        print("\n[4] Defense Disabled.")

    print("\n[5] Generating Synthetic Dataset...")
    gen_path = Path(args.generated_dir)
    generate_training_set(poisoned_clients, gen_path, args.total_images_per_cat)
    
    print("\n[6] Training ResNet...")
    acc = train_resnet(gen_path, txt_files, cat2id, poison_map,
                       epochs=args.epochs, lr=args.lr)
    
    # --- CLEANUP STEP ---
    if gen_path.exists():
        print(f"\n[Cleanup] Removing generated images at {gen_path}...")
        shutil.rmtree(gen_path)
    
    print(f"\n=== Experiment Complete ===")
    print(f"Mode: {args.poison_mode} | Defense: {args.defense} | Reconstruct: {args.reconstruct}")
    print(f"Accuracy: {acc:.2f}%")

if __name__ == "__main__":
    main()