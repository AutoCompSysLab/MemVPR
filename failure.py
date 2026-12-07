import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import re
from PIL import ImageDraw, ImageFont
import textwrap

def _wrap_text_to_width(text, font, max_width_px):
    """Simply wrap text to fit image width"""
    if text is None:
        return ""
    # Roughly estimate width of one character (based on default font)
    avg_char_w = max(6, font.getlength("ABCDEFGHIJKLMNOPQRSTUVWXYZ") / 26.0)
    max_chars = max(10, int(max_width_px / avg_char_w))
    lines = []
    for part in str(text).split("\n"):
        lines.extend(textwrap.wrap(part, width=max_chars) or [""])
    return "\n".join(lines)

def add_caption_below(img: Image.Image, caption: str,
                      font=None, pad=6, fg=(240,240,240), bg=(20,20,20)):
    """Return a new image with a caption area added below the provided img"""
    if font is None:
        font = ImageFont.load_default()

    W, H = img.size
    caption = _wrap_text_to_width(caption, font, max_width_px=W)
    if caption.strip() == "":
        return img

    # Calculate line count
    draw_tmp = ImageDraw.Draw(img)
    # Use textbbox depending on PIL version
    bbox = draw_tmp.multiline_textbbox((0, 0), caption, font=font, spacing=2)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    cap_h = text_h + 2 * pad
    out = Image.new("RGB", (W, H + cap_h), bg)
    out.paste(img, (0, 0))

    draw = ImageDraw.Draw(out)
    draw.multiline_text((pad, H + pad), caption, font=font, fill=fg, spacing=2)
    return out

def add_footer_below(img: Image.Image, footer: str,
                     font=None, pad=8, fg=(240,240,240), bg=(20,20,20)):
    """Attach a footer text block at the bottom of the entire grid"""
    if font is None:
        font = ImageFont.load_default()
    W, H = img.size
    footer = _wrap_text_to_width(footer, font, max_width_px=W)
    if footer.strip() == "":
        return img

    draw_tmp = ImageDraw.Draw(img)
    bbox = draw_tmp.multiline_textbbox((0, 0), footer, font=font, spacing=2)
    text_h = (bbox[3] - bbox[1])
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
# Utils: tensor -> PIL, grid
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
# Dataset views (LOCAL indices!)
# ----------------------------
class _SeqListDataset(Dataset):
    """
    paths: list[str] where each element is "a.jpg,b.jpg,c.jpg"
    returns: (seq[T,3,H,W], local_index, local_index)
    """
    def __init__(self, paths, base_transform=None, dataset_root=None):
        self.paths = paths
        self.base_transform = base_transform
        self.dataset_root = dataset_root

    def __len__(self):
        return len(self.paths)

    def _resolve(self, p: str) -> str:
        # Oxford: absolute paths. Nordland: relative -> dataset_root + rel
        if os.path.isabs(p) and os.path.exists(p):
            return p
        if self.dataset_root is not None:
            cand = os.path.join(self.dataset_root, p)
            return cand
        return p  # last resort

    def __getitem__(self, idx: int):
        seq_str = self.paths[idx]
        frame_list = seq_str.split(",")

        imgs = []
        for fp in frame_list:
            abs_path = self._resolve(fp)
            im = Image.open(abs_path).convert("RGB")
            if self.base_transform is not None:
                im = self.base_transform(im)  # should become tensor [3,H,W]
            imgs.append(im)

        seq = torch.stack(imgs, dim=0)  # [T,3,H,W]
        return seq, torch.tensor(idx, dtype=torch.long), torch.tensor(idx, dtype=torch.long)

# ----------------------------
# Descriptor extraction (LOCAL)
# ----------------------------
@torch.no_grad()
def extract_descriptors_local(model, loader, device="cuda"):
    model.eval().to(device)
    feats = []
    idxs = []
    for seq, index, _ in loader:
        seq = seq.to(device, non_blocking=True)  # [B,T,3,H,W]
        f = model(seq)  # [B,D]
        feats.append(f.detach().cpu())
        idxs.append(index.detach().cpu())
    feats = torch.cat(feats, dim=0)
    idxs = torch.cat(idxs, dim=0)
    return feats, idxs

# ----------------------------
# Failure mining + visualization (LOCAL convention)
# ----------------------------
@torch.no_grad()
def dump_failure_cases(
    model,
    val_dataset,
    out_dir="failure_cases",
    k=10,
    max_cases=50,
    device="cuda",
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    batch_size=32,
    num_workers=4,
    seed=0,
    utm_mode="center",
    save_gt=True,
    save_meta_txt=True,      # ✅ Save txt per case
    draw_captions=True,      # ✅ Caption below each strip
    draw_footer=True,        # ✅ Summary footer below entire grid
):
    """
    LOCAL convention:
      - query index: qi in [0..Q-1]  => val_dataset.q_paths[qi]
      - db index   : ridx in [0..R-1] => val_dataset.db_paths[ridx]
      - positives[qi] are db local indices

    val_dataset should expose:
      - db_paths, q_paths
      - base_transform (or eval transform) (optional)
      - dataset_root (optional, for relative paths like Nordland)
      - get_positives() or pIdx (db local indices)
    """
    os.makedirs(out_dir, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # get positives (length = queries_num)
    if hasattr(val_dataset, "get_positives"):
        positives = val_dataset.get_positives()
    elif hasattr(val_dataset, "pIdx"):
        positives = val_dataset.pIdx
    else:
        raise RuntimeError("val_dataset must expose get_positives() or pIdx")

    # ✅ Sort LOCAL query list: if qIdx exists, use only filtered queries
    q_paths_all = val_dataset.q_paths
    if hasattr(val_dataset, "qIdx"):
        qIdx = np.array(val_dataset.qIdx, dtype=np.int64)  # length == len(positives)
        q_paths = [q_paths_all[i] for i in qIdx.tolist()]
    else:
        qIdx = None
        q_paths = list(q_paths_all)

    db_paths = val_dataset.db_paths
    R = len(db_paths)
    Q = len(positives)          # ✅ Here Q is fixed to the length of positives
    assert len(q_paths) == Q, f"q_paths({len(q_paths)}) != positives({Q})"

    # build local datasets for descriptor extraction
    dataset_root = getattr(val_dataset, "dataset_root", None)
    base_tf = getattr(val_dataset, "base_transform", None)

    db_ds = _SeqListDataset(db_paths, base_transform=base_tf, dataset_root=dataset_root)
    q_ds = _SeqListDataset(q_paths, base_transform=base_tf, dataset_root=dataset_root)

    db_loader = DataLoader(db_ds, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True)
    q_loader  = DataLoader(q_ds,  batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True)

    # extract descriptors
    r_feat, r_idx = extract_descriptors_local(model, db_loader, device=device)  # [R,D], [R]
    q_feat, q_idx = extract_descriptors_local(model, q_loader,  device=device)  # [Q,D], [Q]

    # sanity: ensure local ordering
    # (should be 0..R-1 and 0..Q-1 if shuffle=False)
    assert int(r_idx.min()) == 0 and int(r_idx.max()) == R - 1, f"DB index mismatch: {r_idx[:5]}..."
    assert int(q_idx.min()) == 0 and int(q_idx.max()) == Q - 1, f"Q index mismatch: {q_idx[:5]}..."

    r_feat = F.normalize(r_feat, dim=-1)
    q_feat = F.normalize(q_feat, dim=-1)

    # retrieval (cosine)
    sims = q_feat @ r_feat.T                     # [Q,R]
    topk = torch.topk(sims, k=k, dim=1).indices  # [Q,k]  (db local indices)
    topk = topk.cpu().numpy()

    # find failures: GT not in top-k
    failures = []
    for qi in range(Q):
        gt = np.array(positives[qi], dtype=np.int64)
        if gt.size == 0:
            continue
        if not np.isin(topk[qi], gt).any():
            failures.append(qi)

    print(f"[failure/local] total queries={Q}, failures@{k}={len(failures)}")

    if len(failures) == 0:
        return

    if len(failures) > max_cases:
        failures = random.sample(failures, max_cases)

    # helper: load seq tensor by LOCAL index
    def load_q_seq(qi_local: int) -> torch.Tensor:
        return q_ds[qi_local][0]  # [T,3,H,W]

    def load_db_seq(ridx_local: int) -> torch.Tensor:
        return db_ds[ridx_local][0]  # [T,3,H,W]

    font = ImageFont.load_default()

    for n, qi in enumerate(failures):
        q_seq_str = q_paths[qi]
        q_seq = load_q_seq(qi)
        q_strip = seq_to_strip(q_seq, mean, std)

        gt = np.array(positives[qi], dtype=np.int64)
        gt0 = int(gt[0])

        # Caption: QUERY
        if draw_captions:
            q_strip = add_caption_below(q_strip, f"QUERY | qi={qi}", font=font)

        rows = [[q_strip]]

        gt_strip = None
        gt_dist = None
        if save_gt:
            gt_seq_str = db_paths[gt0]
            gt_seq = load_db_seq(gt0)
            gt_strip = seq_to_strip(gt_seq, mean, std)
            gt_dist = try_dist_query_db(q_seq_str, gt_seq_str, utm_mode=utm_mode)
            if draw_captions:
                dstr = "N/A" if gt_dist is None else f"{gt_dist:.2f}m"
                gt_strip = add_caption_below(gt_strip, f"GT | ridx={gt0} | dist={dstr}", font=font)
            rows.append([gt_strip])

        ret_strips = []
        meta_lines = []
        gt_set = set(map(int, gt.tolist()))

        for rank, ridx in enumerate(topk[qi]):
            ridx = int(ridx)
            r_seq_str = db_paths[ridx]
            r_seq = load_db_seq(ridx)
            strip = seq_to_strip(r_seq, mean, std)

            d = try_dist_query_db(q_seq_str, r_seq_str, utm_mode=utm_mode)
            tag = "GT_POS" if ridx in gt_set else "NEG(wrt GT)"
            dstr = "N/A" if d is None else f"{d:.2f}m"

            meta_lines.append((rank, ridx, d, tag))

            if draw_captions:
                cap = f"rank{rank:02d} | ridx={ridx} | dist={dstr} | {tag}"
                strip = add_caption_below(strip, cap, font=font)

            ret_strips.append(strip)

        rows.append(ret_strips)

        grid = make_grid(rows)

        # Footer summary (if you want it at the bottom of the entire case)
        if draw_footer:
            footer = [f"FAIL CASE {n:03d} | qi={qi} | gt0={gt0}"]
            footer.append(f"q: {q_seq_str}")
            if save_gt and gt_strip is not None:
                footer.append(f"gt: {db_paths[gt0]}")
            footer.append("topk:")
            for (rank, ridx, d, tag) in meta_lines:
                dstr = "N/A" if d is None else f"{d:.2f}m"
                footer.append(f"  rank{rank:02d} ridx={ridx:06d} dist={dstr} {tag}")
            grid = add_footer_below(grid, "\n".join(footer), font=font)

        save_path = os.path.join(out_dir, f"fail_{n:03d}_qi{qi:05d}_gt{gt0:05d}.jpg")
        grid.save(save_path, quality=95)

        # ✅ Save txt
        if save_meta_txt:
            txt_path = os.path.join(out_dir, f"fail_{n:03d}_qi{qi:05d}_gt{gt0:05d}.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(f"FAIL CASE {n:03d}\n")
                f.write(f"qi={qi}\n")
                f.write(f"gt0={gt0}\n")
                f.write(f"q_seq={q_seq_str}\n")
                if save_gt:
                    f.write(f"gt_seq={db_paths[gt0]}\n")
                    f.write(f"gt_dist={('N/A' if gt_dist is None else f'{gt_dist:.2f}m')}\n")
                f.write("\nTOPK:\n")
                for (rank, ridx, d, tag) in meta_lines:
                    dstr = "N/A" if d is None else f"{d:.2f}m"
                    f.write(f"rank{rank:02d} ridx={ridx:06d} dist={dstr} tag={tag}\n")
