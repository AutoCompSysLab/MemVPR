import os
from pathlib import Path
import re
import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from torch.utils.data import Dataset

def _extract_frame_id(p: Path) -> int:
    """
    images-000123.png -> 123
    Extract numbers from filename for sorting/GT matching.
    """
    m = re.search(r"(\d+)", p.stem)
    if m is None:
        raise ValueError(f"Cannot parse frame id from filename: {p.name}")
    return int(m.group(1))

class NordlandDataset(Dataset):
    """
    Nordland_raw/
      summer/ images-xxxxx.png ...
      winter/ images-xxxxx.png ...

    Returns:
      seq: (T, 3, H, W)  (DataLoader batch -> (B, T, 3, H, W))
      index: int  (overall dataset index; [0..num_references+num_queries-1])

    Also exposes:
      num_references: # of reference sequences
      num_queries:    # of query sequences
      ground_truth:   list of positives per query index (0..num_queries-1), each item is list of ref indices
    """

    def __init__(
        self,
        dataset_root: str = None,
        input_transform=None,
        seq_len: int = 3,           # T
        stride: int = 1,
        pad_mode: str = "edge",     # "edge" | "none"
        representative: str = "center",  # "center" | "first" | "last" (For GT matching)
        image_glob: str = "*.png",
        ref_season: str = "summer",
        query_season: str = "winter",
    ):
        super().__init__()
        assert seq_len >= 1 and stride >= 1
        assert pad_mode in ["edge", "none"]
        assert representative in ["center", "first", "last"]

        dataset_root = dataset_root or os.environ.get("NORDLAND_ROOT", "./data/Nordland_raw")
        self.root = Path(dataset_root)
        self.input_transform = input_transform
        self.seq_len = seq_len
        self.stride = stride
        self.pad_mode = pad_mode
        self.representative = representative

        self.ref_dir = self.root / ref_season
        self.qry_dir = self.root / query_season

        if not self.ref_dir.exists():
            raise FileNotFoundError(f"Missing reference season dir: {self.ref_dir}")
        if not self.qry_dir.exists():
            raise FileNotFoundError(f"Missing query season dir: {self.qry_dir}")

        # 1) Collect and sort frame paths (by frame_id)
        self.ref_frames = sorted(list(self.ref_dir.glob(image_glob)), key=_extract_frame_id)
        self.qry_frames = sorted(list(self.qry_dir.glob(image_glob)), key=_extract_frame_id)

        if len(self.ref_frames) == 0:
            raise FileNotFoundError(f"No images found in {self.ref_dir} with glob={image_glob}")
        if len(self.qry_frames) == 0:
            raise FileNotFoundError(f"No images found in {self.qry_dir} with glob={image_glob}")

        # 2) Create "start index" list for sequences (ref / query separately)
        self.ref_starts = self._make_starts(len(self.ref_frames))
        self.qry_starts = self._make_starts(len(self.qry_frames))

        self.num_references = len(self.ref_starts)
        self.num_queries = len(self.qry_starts)

        # 3) Build GT: matching the representative frame_id of query and ref sequences
        self.ground_truth = self._build_gt_by_rep_id()

        # 4) Treat (ref sequence + query sequence) as a single dataset for evaluation compatibility
        self._len = self.num_references + self.num_queries

    def _make_starts(self, n_frames: int):
        if self.pad_mode == "none":
            max_start = n_frames - self.seq_len
            if max_start < 0:
                raise ValueError(f"seq_len={self.seq_len} > num_frames={n_frames}")
            return list(range(0, max_start + 1, self.stride))
        else:
            # edge padding: allows repeating the last frame, so start goes up to the end
            return list(range(0, n_frames, self.stride))

    def _rep_pos(self):
        if self.representative == "first":
            return 0
        if self.representative == "last":
            return self.seq_len - 1
        return self.seq_len // 2  # center

    def _get_seq_indices(self, start: int, n_frames: int):
        idx = np.arange(start, start + self.seq_len, dtype=np.int64)
        if self.pad_mode == "none":
            # Guaranteed by starts
            return idx
        # edge pad
        idx = np.clip(idx, 0, n_frames - 1)
        return idx

    def _load_sequence(self, frames_list, start: int):
        n_frames = len(frames_list)
        idx = self._get_seq_indices(start, n_frames)

        imgs = []
        for i in idx.tolist():
            img = Image.open(frames_list[i]).convert("RGB")
            if self.input_transform is None:
                raise ValueError("input_transform must convert PIL -> torch.Tensor (3,H,W).")
            img = self.input_transform(img)  # (3,H,W)
            imgs.append(img)

        # (T, 3, H, W)
        return imgs, idx

    def _build_gt_by_rep_id(self):
        # ref representative frame_id -> ref_seq_index (store as list for duplicates)
        rep_k = self._rep_pos()
        ref_map = {}

        for ri, start in enumerate(self.ref_starts):
            idx = self._get_seq_indices(start, len(self.ref_frames))
            rep_frame = self.ref_frames[int(idx[rep_k])]
            rep_id = _extract_frame_id(rep_frame)
            ref_map.setdefault(rep_id, []).append(ri)

        gt = []
        for qi, start in enumerate(self.qry_starts):
            idx = self._get_seq_indices(start, len(self.qry_frames))
            rep_frame = self.qry_frames[int(idx[rep_k])]
            rep_id = _extract_frame_id(rep_frame)
            positives = ref_map.get(rep_id, [])
            gt.append(positives)

        return gt

    def __len__(self):
        return self._len

    def __getitem__(self, index: int):
        # ref part
        if index < self.num_references:
            start = self.ref_starts[index]
            imgs, _ = self._load_sequence(self.ref_frames, start)
        else:
            qidx = index - self.num_references
            start = self.qry_starts[qidx]
            imgs, _ = self._load_sequence(self.qry_frames, start)

        # (T, 3, H, W) -> Using torch.stack because imgs are torch.Tensors
        import torch
        seq = torch.stack(imgs, dim=0)  # (T, 3, H, W)

        return seq, index
