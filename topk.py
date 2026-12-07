import os, json, pickle
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Subset
import faiss
from torchvision import transforms as T
from collections import OrderedDict

from vpr_model import VPRModel

# Default dataset roots (override via --dataset_root or environment variables)
NORDLAND_ROOT = os.environ.get("NORDLAND_ROOT", "./data/Nordland_raw")
MSLS_ROOT     = os.environ.get("MSLS_ROOT", "./data/MSLS_vgt")
OXFORD_ROOT   = os.environ.get("OXFORD_ROOT", "./data/Oxford_RobotCar")


# -------- weights loader --------
def load_weights_flex(model, ckpt_path, device="cpu", strict=False):
    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and all(isinstance(k, str) for k in ckpt.keys()):
        sd = ckpt
    else:
        raise RuntimeError(
            f"Unrecognized checkpoint format: "
            f"type={type(ckpt)} "
            f"keys={list(ckpt.keys())[:10] if isinstance(ckpt, dict) else None}"
        )

    if len(sd) > 0 and next(iter(sd.keys())).startswith("module."):
        sd = OrderedDict((k.replace("module.", "", 1), v) for k, v in sd.items())

    missing, unexpected = model.load_state_dict(sd, strict=strict)
    print(f"[load_weights_flex] loaded: missing={len(missing)} unexpected={len(unexpected)}")
    return model


# -------- dump topk --------
@torch.no_grad()
def dump_topk_val_ds(
    model,
    val_ds,
    device="cuda",
    out_dir="topk_dumps",
    tag="model",
    k=10,
    infer_batch_size=16,
    num_workers=8,
    use_ip=True,
    force_l2norm=True,
):
    os.makedirs(out_dir, exist_ok=True)
    model.eval().to(device)

    assert hasattr(val_ds, "database_num") and hasattr(val_ds, "queries_num")
    assert hasattr(val_ds, "db_paths") and hasattr(val_ds, "q_paths")

    R = int(val_ds.database_num)
    Q = int(val_ds.queries_num)

    db_keys = list(val_ds.db_paths)
    q_keys  = list(val_ds.q_paths[i] for i in val_ds.qIdx) if hasattr(val_ds, "qIdx") else list(val_ds.q_paths)

    if hasattr(val_ds, "get_positives"):
        positives = val_ds.get_positives()
    elif hasattr(val_ds, "pIdx"):
        positives = val_ds.pIdx
    else:
        raise RuntimeError("val_ds must expose get_positives() or pIdx")

    assert len(db_keys) == R
    assert len(q_keys) == Q
    assert len(positives) == Q

    db_subset = Subset(val_ds, list(range(0, R)))
    q_subset  = Subset(val_ds, list(range(R, R + Q)))

    db_loader = DataLoader(
        dataset=db_subset,
        batch_size=infer_batch_size,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        shuffle=False,
        collate_fn=None,
    )
    q_loader = DataLoader(
        dataset=q_subset,
        batch_size=infer_batch_size,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        shuffle=False,
        collate_fn=None,
    )

    first_inputs, first_index, _ = next(iter(db_loader))
    first_inputs = first_inputs.to(device, non_blocking=True)
    first_desc = model(first_inputs).detach().float()
    if force_l2norm:
        first_desc = F.normalize(first_desc, dim=-1)
    D = int(first_desc.shape[-1])

    db_feat = np.empty((R, D), dtype="float32")
    q_feat  = np.empty((Q, D), dtype="float32")

    idx0 = first_index.detach().cpu().numpy()
    db_feat[idx0, :] = first_desc.cpu().numpy()

    for inputs, index, _ in tqdm(db_loader, desc=f"[{tag}] DB feats", ncols=100):
        if int(index[0].item()) == int(idx0[0]):
            continue
        inputs = inputs.to(device, non_blocking=True)
        feats = model(inputs).detach().float()
        if force_l2norm:
            feats = F.normalize(feats, dim=-1)
        idx = index.detach().cpu().numpy()
        db_feat[idx, :] = feats.cpu().numpy()

    for inputs, index, _ in tqdm(q_loader, desc=f"[{tag}] Q feats", ncols=100):
        inputs = inputs.to(device, non_blocking=True)
        feats = model(inputs).detach().float()
        if force_l2norm:
            feats = F.normalize(feats, dim=-1)
        idx_global = index.detach().cpu().numpy()
        idx_local  = idx_global - R
        q_feat[idx_local, :] = feats.cpu().numpy()

    index = faiss.IndexFlatIP(D) if use_ip else faiss.IndexFlatL2(D)
    index.add(db_feat)
    _, topk = index.search(q_feat, int(k))
    topk = topk.astype(np.int32)

    np.save(os.path.join(out_dir, f"{tag}_q_keys.npy"),  np.array(q_keys,  dtype=object))
    np.save(os.path.join(out_dir, f"{tag}_db_keys.npy"), np.array(db_keys, dtype=object))
    np.save(os.path.join(out_dir, f"{tag}_topk.npy"), topk)
    with open(os.path.join(out_dir, f"{tag}_gt_pos.pkl"), "wb") as f:
        pickle.dump(positives, f)

    meta = {
        "tag": tag,
        "k": int(k),
        "R": int(R),
        "Q": int(Q),
        "D": int(D),
        "device": device,
        "infer_batch_size": int(infer_batch_size),
        "num_workers": int(num_workers),
        "use_ip": bool(use_ip),
        "force_l2norm": bool(force_l2norm),
        "name": getattr(val_ds, "name", None),
        "split": getattr(val_ds, "split", None),
    }
    with open(os.path.join(out_dir, f"{tag}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"[dump_topk] saved to {out_dir} | topk shape={topk.shape}")
    return topk


# -------- dataset builders --------
def build_nordland_val(args, val_tf):
    from dataloaders.NordlandDataloader import NordlandSplitBaseDataset
    return NordlandSplitBaseDataset(
        dataset_root=args.dataset_root or NORDLAND_ROOT,
        split="val",
        base_transform=val_tf,
        seq_len=args.seq_len,
        ref_season="summer",
        query_season="winter",
        split_ratios=(0.6, 0.2, 0.2),
        pos_tol=args.pos_tol,
        drop_no_pos_queries=True,
    )

def build_msls_val(args, val_tf):
    from dataloaders.dataset import BaseDataset
    return BaseDataset(
        cities=getattr(args, "msls_cities", ""),
        dataset_folder=args.dataset_root or MSLS_ROOT,
        split="val",
        base_transform=val_tf,
        seq_len=args.seq_len,
    )

def build_oxford_val(args, val_tf):
    from dataloaders.OxfordDataloader import OxfordDataset
    return OxfordDataset(
        dataset_folder=args.dataset_root or OXFORD_ROOT,
        split="val",
        base_transform=val_tf,
        seq_len=args.seq_len,
        pos_thresh=args.pos_thresh,
        neg_thresh=args.neg_thresh,
        cut_last_frame=args.cut_last_frame,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--dataset", type=str, required=True, choices=["nordland", "msls", "oxford"])
    ap.add_argument("--dataset_root", type=str, default=None, help="Override dataset root directory")

    ap.add_argument("--seq_len", type=int, default=3)
    ap.add_argument("--mem_size", type=int, default=128)
    ap.add_argument("--mem_imp_rate", type=float, default=0.8)
    ap.add_argument("--resize", type=int, nargs=2, default=[224, 224])
    ap.add_argument("--infer_batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])

    ap.add_argument("--out_dir", type=str, default="topk_dumps")
    ap.add_argument("--tag", type=str, default="model")
    ap.add_argument("--k", type=int, default=10)

    ap.add_argument("--pos_tol", type=int, default=2)       # nordland only
    ap.add_argument("--msls_cities", type=str, default="")  # msls optional

    ap.add_argument("--pos_thresh", type=float, default=10.0)   # oxford
    ap.add_argument("--neg_thresh", type=float, default=10.0)   # oxford
    ap.add_argument("--cut_last_frame", action="store_true")    # oxford

    args = ap.parse_args()

    IMAGENET_MEAN_STD = {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }

    val_tf = T.Compose([
        T.Resize(tuple(args.resize), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN_STD["mean"], std=IMAGENET_MEAN_STD["std"]),
    ])

    if args.dataset == "nordland":
        val_ds = build_nordland_val(args, val_tf)
    elif args.dataset == "msls":
        val_ds = build_msls_val(args, val_tf)
    elif args.dataset == "oxford":
        val_ds = build_oxford_val(args, val_tf)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    model = VPRModel(
        backbone_arch='dinov2_vitb14',
        backbone_config={'num_trainable_blocks': 4, 'return_token': True, 'norm_layer': True},
        agg_arch='SALAD',
        agg_config={'num_channels': 768, 'num_clusters': 64, 'cluster_dim': 128, 'token_dim': 256},
        mem_config={'size': args.mem_size, 'dim': 768, 'imp_rate': args.mem_imp_rate},
        memformer_config={'d': 768, 'n_heads': 8, 'drop_rate': 0.1},
        faiss_gpu=False,
    )
    model = load_weights_flex(model, args.ckpt, device="cpu", strict=False)

    dump_topk_val_ds(
        model=model,
        val_ds=val_ds,
        device=args.device,
        out_dir=args.out_dir,
        tag=args.tag,
        k=args.k,
        infer_batch_size=args.infer_batch_size,
        num_workers=args.num_workers,
        use_ip=True,
        force_l2norm=True,
    )

if __name__ == "__main__":
    main()