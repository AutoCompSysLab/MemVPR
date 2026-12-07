import os
import torch
import faiss
import logging
import numpy as np
from glob import glob
from tqdm import tqdm
from PIL import Image
from os.path import join
from itertools import product
import torch.utils.data as data
import torchvision.transforms as transforms
from torch.utils.data.dataset import Subset
from sklearn.neighbors import NearestNeighbors
from torch.utils.data.dataloader import DataLoader
from utils import RAMEfficient2DMatrix
import re
from pathlib import Path

# =============================================================
#  BaseDataset for Oxford
# =============================================================
class OxfordDataset(data.Dataset):
    def __init__(self, dataset_folder=None, split="train", base_transform=None,
                 seq_len=3, pos_thresh=10, neg_thresh=10, cut_last_frame=False):
        super().__init__()
        dataset_folder = dataset_folder or os.environ.get("OXFORD_ROOT", "./data/Oxford_RobotCar")
        self.dataset_folder = join(dataset_folder, split)
        self.seq_len = seq_len
        if cut_last_frame:
            self.seq_len += 1
        self.base_transform = base_transform

        if not os.path.exists(self.dataset_folder):
            raise FileNotFoundError(f"Folder {self.dataset_folder} does not exist")

        self.init_data(split, pos_thresh, neg_thresh)

        self.images_paths = self.db_paths + [self.q_paths[i] for i in self.qIdx]
        self.database_num = len(self.db_paths)
        self.queries_num = len(self.qIdx)

        self.num_references = self.database_num
        self.num_queries = self.queries_num
        self.ground_truth = self.pIdx  # List of ground truth indices per query

        if cut_last_frame:
            self.__cut_last_frame()

    # =============================================================
    #  Read Oxford RobotCar Data Structure
    # =============================================================
    def init_data(self, split, pos_thresh, neg_thresh):
        logging.info(f"Initializing Oxford dataset ({split})...")

        # Oxford RobotCar folder structure
        database_folder = join(self.dataset_folder, "database")
        queries_folder  = join(self.dataset_folder, "queries")

        self.db_paths, all_db_paths, db_idx_frame_to_seq = build_sequences(database_folder, seq_len=self.seq_len, desc='loading database...')
        self.q_paths,  all_q_paths,  q_idx_frame_to_seq = build_sequences(queries_folder,  seq_len=self.seq_len, desc='loading queries...')

        # Coordinate parsing (read UTM from filename)
        self.database_utms = np.array([parse_utm_from_path(p) for p in all_db_paths])
        self.queries_utms  = np.array([parse_utm_from_path(p) for p in all_q_paths])

        # Query-DB UTM matching (radius pos_thresh)
        knn = NearestNeighbors(n_jobs=-1)
        knn.fit(self.database_utms)
        self.hard_positives_per_query = knn.radius_neighbors(self.queries_utms, radius=pos_thresh, return_distance=False)

        # Add soft positives if split is train
        if split == 'train':
            knn = NearestNeighbors(n_jobs=-1)
            knn.fit(self.database_utms)
            self.soft_positives_per_query = knn.radius_neighbors(self.queries_utms, radius=neg_thresh, return_distance=False)

        # Query-GT index matching
        self.qIdx, self.pIdx, self.nonNegIdx = [], [], []
        self.q_without_pos = 0
        for q in tqdm(range(len(q_idx_frame_to_seq)), ncols=100, desc='Finding positives...'):
            pos_idxs = self.hard_positives_per_query[q]
            if len(pos_idxs) > 0:
                self.qIdx.append(q)
                self.pIdx.append(pos_idxs)
                if split == 'train':
                    self.nonNegIdx.append(self.soft_positives_per_query[q])
            else:
                self.q_without_pos += 1

        self.qIdx = np.array(self.qIdx)
        self.pIdx = np.array(self.pIdx, dtype=object)


    # =============================================================
    def __getitem__(self, index):
        # images_paths[index] is
        # - if seq_len==1: "xxx.jpg"
        # - if seq_len>1: "a.jpg,b.jpg,c.jpg"
        seq_str = self.images_paths[index]
        frame_list = seq_str.split(",")

        imgs = []
        for rel_path in frame_list:
            img_path = join(self.dataset_folder, rel_path)
            im = Image.open(img_path).convert("RGB")
            if self.base_transform is not None:
                im = self.base_transform(im)  # [3,H,W]
            else:
                # Minimum guarantee (if ToTensor is not in base_transform)
                im = transforms.ToTensor()(im)
            imgs.append(im)

        seq = torch.stack(imgs, dim=0)  # [T,3,H,W]

        old_index = index
        return seq, index, old_index

    def __len__(self):
        return len(self.images_paths)

    def get_positives(self):
        return self.pIdx

    def __repr__(self):
        return f"<OxfordBaseDataset: #DB={self.database_num}, #Queries={self.queries_num}>"

    def __cut_last_frame(self):
        for i, seq in enumerate(self.images_paths):
            self.images_paths[i] = ','.join((seq.split(',')[:-1]))
        for i, seq in enumerate(self.db_paths):
            self.db_paths[i] = ','.join((seq.split(',')[:-1]))
        for i, seq in enumerate(self.q_paths):
            self.q_paths[i] = ','.join((seq.split(',')[:-1]))
    
    def save_predictions(self, preds, path, topk=1):
        """
        preds: length num_queries, each element is DB index(es)
        topk:  how many DB candidates to write per line
        """
        # Extract query/DB path source (Supports both Pittsburgh and Base style)
        if hasattr(self, "qImages") and hasattr(self, "dbImages"):
            q_list = self.qImages
            db_list = self.dbImages
            base_dir = Path(getattr(self, "dataset_root", "."))  # default to current path
        elif hasattr(self, "q_paths") and hasattr(self, "db_paths"):
            q_list = self.q_paths
            db_list = self.db_paths
            base_dir = Path(getattr(self, "dataset_folder", "."))
        else:
            raise AttributeError("OxfordDataset: neither (qImages/dbImages) nor (q_paths/db_paths) found.")

        # Normalize preds to numpy array
        preds = np.asarray(preds, dtype=object)

        # Ensure output directory
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with out_path.open('w') as f:
            num_q = len(q_list)
            for i in range(num_q):
                # Query filename (stem without extension)
                q_name = Path(q_list[i]).stem

                # Extract top-k db indices
                db_idxs = np.atleast_1d(preds[i])[:topk]
                # Output by filename stem
                db_names = []
                for j in db_idxs:
                    # j is DB index (0..num_references-1)
                    db_name = Path(db_list[int(j)]).stem
                    db_names.append(db_name)

                f.write(f"{q_name} {' '.join(db_names)}\n")



# =============================================================
#  3️⃣ Extract UTM coordinates from filename
# =============================================================
def parse_utm_from_path(path):
    """
    Example filename:
        Oxford@5734748.896@619927.986@2014-12-16-09-14-09@5715660.jpg
    """
    utm_pattern = re.compile(r"@(?P<x>-?\d+(?:\.\d+)?)@(?P<y>-?\d+(?:\.\d+)?)")
    m = utm_pattern.search(path)
    if not m:
        raise ValueError(f"UTM coords not found in path: {path}")
    return float(m.group("x")), float(m.group("y"))


# =============================================================
#  4️⃣ Sequence Builder (Original logic, only filename parsing enhanced)
# =============================================================

def build_sequences(folder, seq_len=3, desc="loading"):
    """
    folder example: .../test/database or .../test/queries
    Assumes actual files are mixed in folder/sequence/*.jpg.
    Filename example:
      ...@<frame_id>@<timestamp>@.jpg
    """
    # 1) Actual image folder: folder/sequence
    seq_dir = join(folder, "sequence")
    seq_imgs = sorted(glob(join(seq_dir, "*.jpg")))
    if len(seq_imgs) == 0:
        return [], np.array([]), np.array([])

    # 2) Pattern for parsing timestamp: extract last two numbers
    # ...@<frame_id>@<timestamp>@.jpg
    pat = re.compile(r"@(\d+)@(\d+)@\.jpe?g$", re.IGNORECASE)

    times = []
    valid = []
    for p in seq_imgs:
        m = pat.search(p)
        if m:
            # Use timestamp as sorting key (second number)
            times.append(int(m.group(2)))
            valid.append(p)

    if len(valid) == 0:
        return [], np.array([]), np.array([])

    # 3) Sort entirely by timestamp
    order = np.argsort(np.array(times))
    seq_imgs = np.array(valid)[order]
    all_paths = np.array(seq_imgs)

    # 4) Create window
    paths = []
    idx_frame_to_seq = []
    N = len(seq_imgs)

    if seq_len == 1:
        for i in range(N):
            paths.append(seq_imgs[i])
            idx_frame_to_seq.append(np.array([i]))
    else:
        half = seq_len // 2
        for i in range(N):
            if seq_len % 2 == 1:
                # odd: centered window length = seq_len
                if i >= half and i < N - half:
                    idxs = np.arange(i - half, i + half + 1)
                    assert len(idxs) == seq_len
                    paths.append(",".join(seq_imgs[idxs]))
                    idx_frame_to_seq.append(idxs)
            else:
                # even: window length = seq_len (left-aligned around i-half)
                start = i - half
                end = start + seq_len
                if start >= 0 and end <= N:
                    idxs = np.arange(start, end)
                    assert len(idxs) == seq_len
                    paths.append(",".join(seq_imgs[idxs]))
                    idx_frame_to_seq.append(idxs)

    return paths, all_paths, np.array(idx_frame_to_seq)

