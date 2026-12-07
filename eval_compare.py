#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_compare.py
- Compare TWO checkpoints (baseline vs memvpr) on the same validation datasets.
- Prints Recall@K for both, + deltas, + (optional) qualitative cases:
    (A) baseline FAIL -> mem SUCCESS
    (B) mem FAIL
- Assumes your val datasets expose:
    - num_references (or database_num)
    - num_queries (or queries_num)
    - get_positives() (or pIdx / ground_truth)
    - q_paths / db_paths (preferred) OR images_paths fallback

Example:
python eval_compare.py \
  --ckpt_base /path/to/base.ckpt \
  --ckpt_mem  /path/to/mem.ckpt \
  --val_datasets MSLS_seq Oxford \
  --batch_size 512 \
  --topk_case 10 \
  --n_cases 5
"""

import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm

import faiss

from vpr_model import VPRModel
from utils.validation import get_validation_recalls

# Dataloader(s)
from dataloaders.val.NordlandDataset import NordlandDataset
from dataloaders.val.OxfordDataset import OxfordDataset
from dataloaders.dataset import BaseDataset

# If you use MSLS non-seq / test etc, uncomment and wire:
# from dataloaders.val.MapillaryDataset import MSLS
# from dataloaders.val.MapillaryTestDataset import MSLSTest
# from dataloaders.val.PittsburghDataset import PittsburghDataset
# from dataloaders.val.SPEDDataset import SPEDDataset

VAL_DATASETS = [
    'Nordland',
    'Oxford',
    'MSLS_seq',
    # 'MSLS',
    # 'MSLS_Test',
    # 'pitts30k_test',
    # 'pitts250k_test',
    # 'SPED',
]

# ---------------------------
# Transforms / Datasets
# ---------------------------

def input_transform(image_size=None):
    MEAN=[0.485, 0.456, 0.406]; STD=[0.229, 0.224, 0.225]
    if image_size:
        return T.Compose([
            T.Resize(image_size,  interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD)
        ])
    else:
        return T.Compose([
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD)
        ])

def _extract_eval_meta(ds):
    # references
    if hasattr(ds, "num_references"):
        R = ds.num_references
    elif hasattr(ds, "database_num"):
        R = ds.database_num
    else:
        raise RuntimeError("Dataset must expose num_references or database_num.")

    # queries
    if hasattr(ds, "num_queries"):
        Q = ds.num_queries
    elif hasattr(ds, "queries_num"):
        Q = ds.queries_num
    else:
        # sometimes you can infer from total
        Q = None

    # positives
    if hasattr(ds, "get_positives"):
        gt = ds.get_positives()
    elif hasattr(ds, "pIdx"):
        gt = ds.pIdx
    elif hasattr(ds, "ground_truth"):
        gt = ds.ground_truth
    else:
        raise RuntimeError("Dataset must expose get_positives() or pIdx or ground_truth.")

    return R, Q, gt

def get_val_dataset(dataset_name, image_size=None, seq_len=3):
    dataset_name_l = dataset_name.lower()
    transform = input_transform(image_size=image_size)

    if 'nordland' in dataset_name_l:
        ds = NordlandDataset(
            dataset_root=os.environ.get("NORDLAND_ROOT", "./data/Nordland_raw"),
            input_transform=transform,
            seq_len=seq_len,
        )

    elif 'msls_seq' in dataset_name_l:
        ds = BaseDataset(
            cities='',
            dataset_folder=os.environ.get("MSLS_ROOT", "./data/MSLS_vgt"),
            split="val",
            base_transform=transform,
            seq_len=seq_len,
        )
        # make interface consistent
        ds.num_references = ds.database_num
        ds.num_queries = ds.queries_num
        ds.ground_truth = ds.get_positives()

    elif 'oxford' in dataset_name_l:
        ds = OxfordDataset(
            dataset_folder=os.environ.get("OXFORD_ROOT", "./data/Oxford_RobotCar"),
            split='test',
            base_transform=transform,
            seq_len=seq_len,
        )

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    R, Q, gt = _extract_eval_meta(ds)
    return ds, R, Q, gt

# ---------------------------
# Model load / inference
# ---------------------------

def build_model(mem_enable: bool, imp_rate: float, mem_size: int):
    # NOTE: keep this aligned with your training config.
    model = VPRModel(
        backbone_arch='dinov2_vitb14',
        backbone_config={'num_trainable_blocks': 4, 'return_token': True, 'norm_layer': True},
        agg_arch='SALAD',
        agg_config={'num_channels': 768, 'num_clusters': 64, 'cluster_dim': 128, 'token_dim': 256},
        mem_config={'size': mem_size, 'dim': 768, 'imp_rate': imp_rate} if mem_enable else {'size': 0, 'dim': 768, 'imp_rate': imp_rate},
        memformer_config={'d': 768, 'n_heads': 8, 'drop_rate': 0.1},
    )
    return model

def load_model(ckpt_path: str, mem_enable: bool, imp_rate: float, mem_size: int, device: str):
    model = build_model(mem_enable=mem_enable, imp_rate=imp_rate, mem_size=mem_size)

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    print(f"\n[LOAD] {ckpt_path}")
    print("  missing keys:", missing[:20], "..." if len(missing) > 20 else "")
    print("  unexpected keys:", unexpected[:20], "..." if len(unexpected) > 20 else "")
    print(f"  #missing={len(missing)}  #unexpected={len(unexpected)}")

    model = model.eval().to(device)
    return model

@torch.no_grad()
def get_descriptors(model, dataloader, device, amp_dtype=torch.float16):
    descs = []
    # batch may be (imgs, labels) or (imgs, idx, old_idx) or imgs
    autocast_on = (device.startswith("cuda"))
    for batch in tqdm(dataloader, desc="Extracting descriptors", leave=False):
        imgs = batch[0] if isinstance(batch, (list, tuple)) else batch
        imgs = imgs.to(device, non_blocking=True)
        if autocast_on:
            with torch.autocast(device_type='cuda', dtype=amp_dtype):
                out = model(imgs)
        else:
            out = model(imgs)
        descs.append(out.detach().cpu())
    return torch.cat(descs, dim=0)

# ---------------------------
# Case mining (baseline vs mem)
# ---------------------------

def _normalize(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(x, dim=1)

def _faiss_topk(r_list: torch.Tensor, q_list: torch.Tensor, topk: int = 10):
    r = _normalize(r_list).cpu().numpy().astype(np.float32)
    q = _normalize(q_list).cpu().numpy().astype(np.float32)

    index = faiss.IndexFlatIP(r.shape[1])
    index.add(r)
    D, I = index.search(q, topk)
    return I, D

def _is_success_at_k(topk_I: np.ndarray, gt, k: int):
    Q = topk_I.shape[0]
    success = np.zeros(Q, dtype=np.bool_)

    for qi in range(Q):
        pos = gt[qi]
        if isinstance(pos, (list, tuple)):
            pos_set = set(pos)
        elif isinstance(pos, np.ndarray):
            pos_set = set(pos.tolist())
        else:
            pos_set = {int(pos)}
        retrieved = topk_I[qi, :k].tolist()
        success[qi] = any(r in pos_set for r in retrieved)

    return success

def _get_q_str(ds, q_idx):
    if hasattr(ds, "q_paths"):
        return ds.q_paths[q_idx]
    # fallback: images_paths holds [references + queries]
    if hasattr(ds, "images_paths") and hasattr(ds, "num_references"):
        return ds.images_paths[ds.num_references + q_idx]
    raise RuntimeError("Dataset does not expose q_paths or images_paths+num_references")

def _get_db_str(ds, db_idx):
    if hasattr(ds, "db_paths"):
        return ds.db_paths[db_idx]
    if hasattr(ds, "images_paths"):
        return ds.images_paths[db_idx]
    raise RuntimeError("Dataset does not expose db_paths or images_paths")

def _print_case(ds, q_idx: int, topk_db: np.ndarray, gt, tag: str, max_show_db=5):
    q_str = _get_q_str(ds, q_idx)
    q_frames = q_str.split(",")

    pos = gt[q_idx]
    pos_list = pos.tolist() if isinstance(pos, np.ndarray) else list(pos) if isinstance(pos, (list, tuple)) else [int(pos)]
    pos_set = set(pos_list)

    print(f"\n[{tag}] query #{q_idx}")
    print("  Query frames:")
    for f in q_frames:
        print("    ", f)

    print("  GT positive db idx:", pos_list[:10], "..." if len(pos_list) > 10 else "")

    print(f"  Retrieved top-{min(len(topk_db), max_show_db)} db:")
    for rank, dbi in enumerate(topk_db[:max_show_db], start=1):
        dbi = int(dbi)
        db_str = _get_db_str(ds, dbi)
        db_frames = db_str.split(",")
        hit = " <GT>" if dbi in pos_set else ""
        print(f"    #{rank} db_idx={dbi}{hit}")
        for f in db_frames[:3]:
            print("       ", f)
        if len(db_frames) > 3:
            print("        ...")

def mine_cases(ds, r_base, q_base, r_mem, q_mem, gt, k=10, n_each=5, seed=0, max_show_db=5):
    I_base, _ = _faiss_topk(r_base, q_base, topk=k)
    I_mem,  _ = _faiss_topk(r_mem,  q_mem,  topk=k)

    suc_base = _is_success_at_k(I_base, gt, k=k)
    suc_mem  = _is_success_at_k(I_mem,  gt, k=k)

    idx_improve = np.where((~suc_base) & (suc_mem))[0]
    idx_mem_fail = np.where(~suc_mem)[0]

    rng = np.random.default_rng(seed)
    rng.shuffle(idx_improve)
    rng.shuffle(idx_mem_fail)

    pick_improve = idx_improve[:n_each]
    pick_fail    = idx_mem_fail[:n_each]

    print("\n================= CASE MINING SUMMARY =================")
    print(f"total queries: {len(suc_mem)}")
    print(f"baseline success@{k}: {suc_base.mean():.4f}")
    print(f"mem      success@{k}: {suc_mem.mean():.4f}")
    print(f"improved (base fail -> mem success): {len(idx_improve)}")
    print(f"mem failures: {len(idx_mem_fail)}")
    print("=======================================================\n")

    print(f"\n==== [A] baseline FAIL -> mem SUCCESS  (show {len(pick_improve)}) ====")
    for qi in pick_improve:
        _print_case(ds, int(qi), I_mem[qi], gt, tag=f"IMPROVE@{k}", max_show_db=max_show_db)

    print(f"\n==== [B] mem FAIL  (show {len(pick_fail)}) ====")
    for qi in pick_fail:
        _print_case(ds, int(qi), I_mem[qi], gt, tag=f"MEM_FAIL@{k}", max_show_db=max_show_db)

# ---------------------------
# Main
# ---------------------------

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    p.add_argument("--ckpt_base", type=str, required=True, help="baseline checkpoint path")
    p.add_argument("--ckpt_mem",  type=str, required=True, help="memvpr checkpoint path")

    p.add_argument("--val_datasets", nargs="+", default=["MSLS_seq"], choices=VAL_DATASETS)
    p.add_argument("--image_size", nargs="*", default=None, help="int or (h w)")
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=16)

    p.add_argument("--faiss_gpu", action="store_true", help="(optional) not used here; IndexFlatIP is CPU")
    p.add_argument("--k_values", nargs="+", type=int, default=[1, 5, 10, 15, 20, 25])

    # mem config used to instantiate model skeleton
    p.add_argument("--seq_len", type=int, default=3, help="sequence length T")
    p.add_argument("--mem_imp_rate", type=float, default=0.8)
    p.add_argument("--mem_size", type=int, default=128)

    # AMP
    p.add_argument("--amp_dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--device", type=str, default="cuda")

    # case mining
    p.add_argument("--do_cases", action="store_true", help="print qualitative cases")
    p.add_argument("--topk_case", type=int, default=10)
    p.add_argument("--n_cases", type=int, default=5)
    p.add_argument("--case_seed", type=int, default=0)
    p.add_argument("--case_show_db", type=int, default=5)

    args = p.parse_args()

    if args.image_size:
        if len(args.image_size) == 1:
            s = int(args.image_size[0])
            args.image_size = (s, s)
        elif len(args.image_size) == 2:
            args.image_size = (int(args.image_size[0]), int(args.image_size[1]))
        else:
            raise ValueError("Invalid --image_size")

    if args.amp_dtype == "fp16":
        args.amp_torch_dtype = torch.float16
    elif args.amp_dtype == "bf16":
        args.amp_torch_dtype = torch.bfloat16
    else:
        args.amp_torch_dtype = None  # disable autocast

    return args


import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageDraw, ImageFont
import textwrap
import re

# ----------------------------
# Text helpers
# ----------------------------
def _wrap_text_to_width(text, font, max_width_px):
    if text is None:
        return ""
    avg_char_w = max(6, font.getlength("ABCDEFGHIJKLMNOPQRSTUVWXYZ") / 26.0)
    max_chars = max(10, int(max_width_px / avg_char_w))
    lines = []
    for part in str(text).split("\n"):
        lines.extend(textwrap.wrap(part, width=max_chars) or [""])
    return "\n".join(lines)

def add_caption_below(img: Image.Image, caption: str,
                      font=None, pad=6, fg=(240,240,240), bg=(20,20,20)):
    if font is None:
        font = ImageFont.load_default()
    W, H = img.size
    caption = _wrap_text_to_width(caption, font, max_width_px=W)
    if caption.strip() == "":
        return img
    draw_tmp = ImageDraw.Draw(img)
    bbox = draw_tmp.multiline_textbbox((0, 0), caption, font=font, spacing=2)
    text_h = bbox[3] - bbox[1]
    cap_h = text_h + 2 * pad
    out = Image.new("RGB", (W, H + cap_h), bg)
    out.paste(img, (0, 0))
    draw = ImageDraw.Draw(out)
    draw.multiline_text((pad, H + pad), caption, font=font, fill=fg, spacing=2)
    return out

def add_footer_below(img: Image.Image, footer: str,
                     font=None, pad=8, fg=(240,240,240), bg=(20,20,20)):
    if font is None:
        font = ImageFont.load_default()
    W, H = img.size
    footer = _wrap_text_to_width(footer, font, max_width_px=W)
    if footer.strip() == "":
        return img
    draw_tmp = ImageDraw.Draw(img)
    bbox = draw_tmp.multiline_textbbox((0, 0), footer, font=font, spacing=2)
    text_h = bbox[3] - bbox[1]
    block_h = text_h + 2 * pad
    out = Image.new("RGB", (W, H + block_h), bg)
    out.paste(img, (0, 0))
    draw = ImageDraw.Draw(out)
    draw.multiline_text((pad, H + pad), footer, font=font, fill=fg, spacing=2)
    return out

# ----------------------------
# Optional: distance (UTM in filename)
# ----------------------------
def parse_utm_from_frame_path(p: str):
    m = re.search(r"@(?P<x>-?\d+(?:\.\d+)?)@(?P<y>-?\d+(?:\.\d+)?)@", p)
    if m is None:
        raise ValueError(f"UTM parse failed: {p}")
    return float(m.group("x")), float(m.group("y"))

def seq_rep_utm(seq_path_str: str, mode="center"):
    frames = seq_path_str.split(",")
    if len(frames) == 0:
        raise ValueError("Empty sequence path string")
    if mode == "center":
        mid = len(frames) // 2
        return parse_utm_from_frame_path(frames[mid])
    xs, ys = [], []
    for f in frames:
        x, y = parse_utm_from_frame_path(f)
        xs.append(x); ys.append(y)
    return float(np.mean(xs)), float(np.mean(ys))

def dist_m(a, b):
    ax, ay = a; bx, by = b
    return float(np.hypot(ax - bx, ay - by))

def try_dist_query_db(q_seq_str, db_seq_str, utm_mode="center"):
    try:
        q_xy = seq_rep_utm(q_seq_str, mode=utm_mode)
        d_xy = seq_rep_utm(db_seq_str, mode=utm_mode)
        return dist_m(q_xy, d_xy)
    except Exception:
        return None

# ----------------------------
# Tensor->PIL and grid
# ----------------------------
def denorm_img(t: torch.Tensor, mean, std):
    x = t.detach().cpu().float().clone()
    for c in range(3):
        x[c] = x[c] * std[c] + mean[c]
    x = torch.clamp(x, 0, 1)
    x = (x * 255.0).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(x)

def seq_to_strip(seq_t: torch.Tensor, mean, std, pad=2):
    frames = [denorm_img(seq_t[i], mean, std) for i in range(seq_t.shape[0])]
    w = sum(im.size[0] for im in frames) + pad * (len(frames) - 1)
    h = max(im.size[1] for im in frames)
    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    x = 0
    for im in frames:
        canvas.paste(im, (x, 0))
        x += im.size[0] + pad
    return canvas

def make_grid(rows, pad=8, bg=(20,20,20)):
    row_imgs = []
    for r in rows:
        w = sum(im.size[0] for im in r) + pad * (len(r) - 1)
        h = max(im.size[1] for im in r)
        row = Image.new("RGB", (w, h), bg)
        x = 0
        for im in r:
            row.paste(im, (x, 0))
            x += im.size[0] + pad
        row_imgs.append(row)

    W = max(im.size[0] for im in row_imgs)
    H = sum(im.size[1] for im in row_imgs) + pad * (len(row_imgs) - 1)
    canvas = Image.new("RGB", (W, H), bg)
    y = 0
    for im in row_imgs:
        canvas.paste(im, (0, y))
        y += im.size[1] + pad
    return canvas

# ----------------------------
# Sequence loader (LOCAL indices)
# ----------------------------
class _SeqListDataset(Dataset):
    def __init__(self, paths, base_transform=None, dataset_root=None):
        self.paths = paths
        self.base_transform = base_transform
        self.dataset_root = dataset_root

    def __len__(self):
        return len(self.paths)

    def _resolve(self, p: str) -> str:
        if os.path.isabs(p) and os.path.exists(p):
            return p
        if self.dataset_root is not None:
            return os.path.join(self.dataset_root, p)
        return p

    def __getitem__(self, idx: int):
        seq_str = self.paths[idx]
        frame_list = seq_str.split(",")
        imgs = []
        for fp in frame_list:
            abs_path = self._resolve(fp)
            im = Image.open(abs_path).convert("RGB")
            if self.base_transform is not None:
                im = self.base_transform(im)
            imgs.append(im)
        seq = torch.stack(imgs, dim=0)  # [T,3,H,W]
        return seq

# ----------------------------
# dataset adapter: make (db_paths, q_paths, positives) robust
# ----------------------------
def _extract_local_interface(val_dataset):
    """
    Returns:
      db_paths: list[str]
      q_paths: list[str]
      positives: array-like length Q, each element is list/np array of db local indices
      base_tf, dataset_root
    """
    # positives
    if hasattr(val_dataset, "get_positives"):
        positives = val_dataset.get_positives()
    elif hasattr(val_dataset, "pIdx"):
        positives = val_dataset.pIdx
    elif hasattr(val_dataset, "ground_truth"):
        positives = val_dataset.ground_truth
    else:
        raise RuntimeError("val_dataset must expose get_positives() or pIdx or ground_truth")

    base_tf = getattr(val_dataset, "base_transform", None)
    dataset_root = getattr(val_dataset, "dataset_root", None)

    # paths
    if hasattr(val_dataset, "db_paths") and hasattr(val_dataset, "q_paths"):
        db_paths_all = list(val_dataset.db_paths)
        q_paths_all = list(val_dataset.q_paths)

        # If qIdx is defined as "indices of filtered queries out of original q_paths", apply it
        if hasattr(val_dataset, "qIdx"):
            qIdx = np.array(val_dataset.qIdx, dtype=np.int64)
            # Typically split datasets set qIdx as identity, but just in case of mismatch
            if len(qIdx) == len(positives) and len(q_paths_all) >= int(qIdx.max()) + 1:
                q_paths = [q_paths_all[i] for i in qIdx.tolist()]
            else:
                q_paths = q_paths_all
        else:
            q_paths = q_paths_all

        db_paths = db_paths_all
        Q = len(positives)
        assert len(q_paths) == Q, f"q_paths({len(q_paths)}) != positives({Q})"
        return db_paths, q_paths, positives, base_tf, dataset_root

    # fallback: images_paths + num_references
    if hasattr(val_dataset, "images_paths") and hasattr(val_dataset, "num_references"):
        imgs = list(val_dataset.images_paths)
        R = int(val_dataset.num_references)
        db_paths = imgs[:R]
        q_paths = imgs[R:]
        Q = len(positives)
        assert len(q_paths) == Q, f"q_paths({len(q_paths)}) != positives({Q})"
        return db_paths, q_paths, positives, base_tf, dataset_root

    raise RuntimeError("Dataset does not expose (db_paths,q_paths) or (images_paths,num_references)")

# ----------------------------
# Core: compare-failure visualization from TOPK (no model forward)
# ----------------------------
@torch.no_grad()
def dump_compare_cases_from_topk(
    val_dataset,
    topk_A,              # np.ndarray [Q,k] db local
    topk_B,              # np.ndarray [Q,k] db local
    out_dir,
    k=10,
    max_cases=50,
    seed=0,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    utm_mode="center",
    mode="A_fail_B_succ",     # or "A_succ_B_fail"
    draw_captions=True,
    draw_footer=True,
    save_gt=True,
):
    """
    Extract A/B comparison cases and visualize them.
      - A_fail_B_succ: GT not in topk_A AND GT in topk_B
      - A_succ_B_fail: GT in topk_A AND GT not in topk_B
    """
    os.makedirs(out_dir, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)

    db_paths, q_paths, positives, base_tf, dataset_root = _extract_local_interface(val_dataset)
    db_ds = _SeqListDataset(db_paths, base_transform=base_tf, dataset_root=dataset_root)
    q_ds  = _SeqListDataset(q_paths,  base_transform=base_tf, dataset_root=dataset_root)

    topk_A = np.asarray(topk_A)
    topk_B = np.asarray(topk_B)
    Q = len(positives)
    assert topk_A.shape[0] == Q and topk_B.shape[0] == Q, f"topk shape mismatch: {topk_A.shape}, {topk_B.shape}, Q={Q}"

    # pick cases
    cases = []
    for qi in range(Q):
        gt = np.array(positives[qi], dtype=np.int64)
        if gt.size == 0:
            continue
        hit_A = np.isin(topk_A[qi, :k], gt).any()
        hit_B = np.isin(topk_B[qi, :k], gt).any()

        if mode == "A_fail_B_succ":
            ok = (not hit_A) and hit_B
        elif mode == "A_succ_B_fail":
            ok = hit_A and (not hit_B)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if ok:
            cases.append(qi)

    print(f"[compare_cases] mode={mode}  Q={Q}  found={len(cases)}")

    if len(cases) == 0:
        return

    if len(cases) > max_cases:
        cases = random.sample(cases, max_cases)

    font = ImageFont.load_default()

    for n, qi in enumerate(cases):
        q_seq_str = q_paths[qi]
        q_seq = q_ds[qi]
        q_strip = seq_to_strip(q_seq, mean, std)
        if draw_captions:
            q_strip = add_caption_below(q_strip, f"QUERY | qi={qi}", font=font)

        gt = np.array(positives[qi], dtype=np.int64)
        gt0 = int(gt[0])
        gt_set = set(map(int, gt.tolist()))

        rows = [[q_strip]]

        gt_dist = None
        if save_gt:
            gt_seq_str = db_paths[gt0]
            gt_seq = db_ds[gt0]
            gt_strip = seq_to_strip(gt_seq, mean, std)
            gt_dist = try_dist_query_db(q_seq_str, gt_seq_str, utm_mode=utm_mode)
            if draw_captions:
                dstr = "N/A" if gt_dist is None else f"{gt_dist:.2f}m"
                gt_strip = add_caption_below(gt_strip, f"GT | ridx={gt0} | dist={dstr}", font=font)
            rows.append([gt_strip])

        # A row
        A_strips = []
        A_meta = []
        for rank, ridx in enumerate(topk_A[qi, :k].tolist()):
            ridx = int(ridx)
            r_seq_str = db_paths[ridx]
            r_seq = db_ds[ridx]
            strip = seq_to_strip(r_seq, mean, std)
            d = try_dist_query_db(q_seq_str, r_seq_str, utm_mode=utm_mode)
            tag = "GT_POS" if ridx in gt_set else "NEG(wrt GT)"
            dstr = "N/A" if d is None else f"{d:.2f}m"
            A_meta.append((rank, ridx, d, tag))
            if draw_captions:
                strip = add_caption_below(strip, f"A rank{rank:02d} ridx={ridx} dist={dstr} {tag}", font=font)
            A_strips.append(strip)
        rows.append(A_strips)

        # B row
        B_strips = []
        B_meta = []
        for rank, ridx in enumerate(topk_B[qi, :k].tolist()):
            ridx = int(ridx)
            r_seq_str = db_paths[ridx]
            r_seq = db_ds[ridx]
            strip = seq_to_strip(r_seq, mean, std)
            d = try_dist_query_db(q_seq_str, r_seq_str, utm_mode=utm_mode)
            tag = "GT_POS" if ridx in gt_set else "NEG(wrt GT)"
            dstr = "N/A" if d is None else f"{d:.2f}m"
            B_meta.append((rank, ridx, d, tag))
            if draw_captions:
                strip = add_caption_below(strip, f"B rank{rank:02d} ridx={ridx} dist={dstr} {tag}", font=font)
            B_strips.append(strip)
        rows.append(B_strips)

        grid = make_grid(rows)

        if draw_footer:
            footer = []
            footer.append(f"COMPARE CASE {n:03d} | mode={mode} | qi={qi} | gt0={gt0}")
            footer.append(f"q: {q_seq_str}")
            footer.append(f"gt: {db_paths[gt0]}")
            footer.append(f"A(top{k}) and B(top{k}) shown below.")
            grid = add_footer_below(grid, "\n".join(footer), font=font)

        save_path = os.path.join(out_dir, f"cmp_{n:03d}_{mode}_qi{qi:05d}_gt{gt0:05d}.jpg")
        grid.save(save_path, quality=95)


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = True

    device = args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu"

    # baseline: mem disabled (skeleton uses empty mem modules)
    model_base = load_model(
        args.ckpt_base,
        mem_enable=False,
        imp_rate=args.mem_imp_rate,
        mem_size=args.mem_size,
        device=device,
    )

    # memvpr: mem enabled
    model_mem = load_model(
        args.ckpt_mem,
        mem_enable=True,
        imp_rate=args.mem_imp_rate,
        mem_size=args.mem_size,
        device=device,
    )

    print("\n================= START EVAL COMPARE =================")
    print("datasets:", args.val_datasets)
    print("k_values:", args.k_values)
    print("batch_size:", args.batch_size)
    print("device:", device)
    print("amp:", args.amp_dtype)
    print("======================================================\n")

    for val_name in args.val_datasets:
        ds, R, Q, gt = get_val_dataset(val_name, args.image_size, seq_len=args.seq_len)
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

        print(f"\n================= {val_name} =================")
        print(f"[meta] num_references={R}  num_queries={Q if Q is not None else 'unknown'}")

        # descriptors
        if args.amp_torch_dtype is None or not device.startswith("cuda"):
            amp_dtype = torch.float16  # ignored
            desc_base = get_descriptors(model_base, loader, device, amp_dtype=amp_dtype)
            desc_mem  = get_descriptors(model_mem,  loader, device, amp_dtype=amp_dtype)
        else:
            desc_base = get_descriptors(model_base, loader, device, amp_dtype=args.amp_torch_dtype)
            desc_mem  = get_descriptors(model_mem,  loader, device, amp_dtype=args.amp_torch_dtype)

        # --- (A) For recall computation: original tensor as-is ---
        r_base_raw = desc_base[:R]; q_base_raw = desc_base[R:]
        r_mem_raw  = desc_mem[:R];  q_mem_raw  = desc_mem[R:]

        print("\n[baseline] recalls")
        preds_base = get_validation_recalls(
            r_list=r_base_raw, q_list=q_base_raw,
            k_values=args.k_values,
            gt=gt,
            print_results=True,
            dataset_name=val_name + "_BASE",
            faiss_gpu=False,
            testing=False,
        )

        print("\n[memvpr] recalls")
        preds_mem = get_validation_recalls(
            r_list=r_mem_raw, q_list=q_mem_raw,
            k_values=args.k_values,
            gt=gt,
            print_results=True,
            dataset_name=val_name + "_MEM",
            faiss_gpu=False,
            testing=False,
        )

        # delta table
        if isinstance(preds_base, dict) and isinstance(preds_mem, dict):
            print("\n[DELTA] (mem - base)")
            for k in args.k_values:
                vb = float(preds_base.get(k, np.nan))
                vm = float(preds_mem.get(k, np.nan))
                print(f"  R@{k:<3d}: base={vb:.4f}  mem={vm:.4f}  delta={vm - vb:+.4f}")

        # --- (B) For top-k visualization: normalize + move to CPU ---
        # NOTE: If Q is large, the (Q,R) matrix will be too big and might cause OOM.
        #       For now, keep KVIS small, or consider changing to 'streaming topk'.
        r_base_n = torch.nn.functional.normalize(r_base_raw, dim=-1).cpu()
        q_base_n = torch.nn.functional.normalize(q_base_raw, dim=-1).cpu()
        r_mem_n  = torch.nn.functional.normalize(r_mem_raw,  dim=-1).cpu()
        q_mem_n  = torch.nn.functional.normalize(q_mem_raw,  dim=-1).cpu()

        KVIS = 10
        topk_base = torch.topk(q_base_n @ r_base_n.T, k=KVIS, dim=1).indices.numpy()
        topk_mem  = torch.topk(q_mem_n  @ r_mem_n.T,  k=KVIS, dim=1).indices.numpy()

        out_dir = f"failure_cases_compare/{val_name}"
        dump_compare_cases_from_topk(
            val_dataset=ds,          # pass ds
            topk_A=topk_base,
            topk_B=topk_mem,
            out_dir=out_dir,
            k=KVIS,
            max_cases=50,
            seed=0,
            mode="A_fail_B_succ",
        )

        # cases (Choose the normalized or original tensor depending on what mine_cases needs)
        if args.do_cases:
            try:
                mine_cases(
                    ds=ds,
                    r_base=r_base_n, q_base=q_base_n,
                    r_mem=r_mem_n,   q_mem=q_mem_n,
                    gt=gt,
                    k=args.topk_case,
                    n_each=args.n_cases,
                    seed=args.case_seed,
                    max_show_db=args.case_show_db,
                )
            except Exception as e:
                print("[WARN] case mining failed:", repr(e))

        # free
        del desc_base, desc_mem
        del r_base_raw, q_base_raw, r_mem_raw, q_mem_raw
        del r_base_n, q_base_n, r_mem_n, q_mem_n
        torch.cuda.empty_cache()

        print(f"================= DONE {val_name} =================\n")

    print("ALL DONE.")

if __name__ == "__main__":
    main()
