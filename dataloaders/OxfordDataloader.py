# dataloaders/OxfordDataModule.py
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torchvision import transforms as T

import os
import torch
import faiss
import logging
import numpy as np
from glob import glob
from tqdm import tqdm
from PIL import Image
from os.path import join
import torch.utils.data as data
import torchvision.transforms as transforms
from sklearn.neighbors import NearestNeighbors
import re


def collate_fn(batch):
    """
    batch: list of (images_seq, triplets_local_indexes, triplets_global_indexes)
      - images_seq: [12, T, 3, H, W]
      - triplets_local_indexes: [nNeg, 3]
      - triplets_global_indexes: [12]

    returns:
      - images: [B*12, T, 3, H, W]
      - triplets_local_indexes: [B*nNeg, 3]   (local index가 images에 맞게 offset 적용됨)
      - triplets_global_indexes: [B, 12]
    """
    images_seq = torch.stack([e[0] for e in batch], dim=0)  # [B,12,T,3,H,W]
    B, K, T, C, H, W = images_seq.shape

    images = images_seq.view(B * K, T, C, H, W)  # [B*12,T,3,H,W]

    triplets_local = torch.cat([e[1][None] for e in batch], dim=0)   # [B,nNeg,3]
    triplets_global = torch.cat([e[2][None] for e in batch], dim=0)  # [B,12]

    # local index offset: 각 배치 샘플마다 12씩 밀어줌
    for i in range(B):
        triplets_local[i] += K * i

    triplets_local = triplets_local.view(-1, 3)  # [B*nNeg,3]
    return images, triplets_local, triplets_global

# =============================================================
#  1) 파일명에서 UTM 좌표 추출
# =============================================================
def parse_utm_from_path(path):
    utm_pattern = re.compile(r"@(?P<x>-?\d+(?:\.\d+)?)@(?P<y>-?\d+(?:\.\d+)?)")
    m = utm_pattern.search(path)
    if not m:
        raise ValueError(f"UTM coords not found in path: {path}")
    return float(m.group("x")), float(m.group("y"))

# =============================================================
#  2) 시퀀스 빌더
# =============================================================
def build_sequences(folder, seq_len=3, desc="loading"):
    seq_dir = join(folder, "sequence")
    seq_imgs = sorted(glob(join(seq_dir, "*.jpg")))
    if len(seq_imgs) == 0:
        return [], np.array([]), np.array([])

    pat = re.compile(r"@(\d+)@(\d+)@\.jpe?g$", re.IGNORECASE)

    times, valid = [], []
    for p in seq_imgs:
        m = pat.search(p)
        if m:
            times.append(int(m.group(2)))
            valid.append(p)

    if len(valid) == 0:
        return [], np.array([]), np.array([])

    order = np.argsort(np.array(times))
    seq_imgs = np.array(valid)[order]
    all_paths = np.array(seq_imgs)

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
                if i >= half and i < N - half:
                    idxs = np.arange(i - half, i + half + 1)
                    paths.append(",".join(seq_imgs[idxs]))
                    idx_frame_to_seq.append(idxs)
            else:
                start = i - half
                end = start + seq_len
                if start >= 0 and end <= N:
                    idxs = np.arange(start, end)
                    paths.append(",".join(seq_imgs[idxs]))
                    idx_frame_to_seq.append(idxs)

    return paths, all_paths, np.array(idx_frame_to_seq)

# =============================================================
#  3) Oxford BaseDataset (Val/Test용)
# =============================================================
class OxfordDataset(data.Dataset):
    def __init__(
        self,
        dataset_folder=None,
        split="train",
        base_transform=None,
        seq_len=3,
        pos_thresh=10,
        neg_thresh=10,
        cut_last_frame=False,
    ):
        super().__init__()
        dataset_folder = dataset_folder or os.environ.get("OXFORD_ROOT", "./data/Oxford_RobotCar")
        self.name = f"oxford_{split}"
        self.dataset_folder = join(dataset_folder, split)
        self.seq_len = seq_len + (1 if cut_last_frame else 0)
        self.base_transform = base_transform

        if not os.path.exists(self.dataset_folder):
            raise FileNotFoundError(f"Folder {self.dataset_folder} does not exist")

        self.init_data(split, pos_thresh, neg_thresh)

        # images_paths: [DB ...] + [Queries ... (qIdx로 필터된 것만)]
        self.images_paths = self.db_paths + [self.q_paths[i] for i in self.qIdx]
        self.database_num = len(self.db_paths)
        self.queries_num = len(self.qIdx)

        self.num_references = self.database_num
        self.num_queries = self.queries_num
        self.ground_truth = self.pIdx

        if cut_last_frame:
            self.__cut_last_frame()

    def init_data(self, split, pos_thresh, neg_thresh):
        logging.info(f"Initializing Oxford dataset ({split})...")

        database_folder = join(self.dataset_folder, "database")
        queries_folder  = join(self.dataset_folder, "queries")

        # seq_paths: "a.jpg,b.jpg,c.jpg" 형태(시퀀스 단위)
        # all_*_paths: 시퀀스 디렉토리의 모든 프레임(프레임 단위)
        # *_seq2frames: 각 시퀀스가 어떤 프레임 인덱스들을 포함하는지 (seq -> frame idxs)
        self.db_paths, all_db_paths, db_seq2frames = build_sequences(
            database_folder, seq_len=self.seq_len, desc="loading database..."
        )
        self.q_paths,  all_q_paths,  q_seq2frames  = build_sequences(
            queries_folder,  seq_len=self.seq_len, desc="loading queries..."
        )

        if len(self.db_paths) == 0 or len(self.q_paths) == 0:
            raise RuntimeError(f"Empty sequences: #db_seq={len(self.db_paths)}, #q_seq={len(self.q_paths)}")

        # --- 프레임 단위 UTM 추출 ---
        all_db_utms = np.array([parse_utm_from_path(p) for p in all_db_paths], dtype=np.float32)
        all_q_utms  = np.array([parse_utm_from_path(p) for p in all_q_paths],  dtype=np.float32)

        # --- 시퀀스 단위 대표 UTM (중앙 프레임 UTM) ---
        def seq_utms_from_frames(all_utms, seq2frames):
            seq_utms = []
            for idxs in seq2frames:  # idxs: np.array([...]) frame indices
                mid = len(idxs) // 2
                seq_utms.append(all_utms[int(idxs[mid])])
            return np.asarray(seq_utms, dtype=np.float32)

        self.database_utms = seq_utms_from_frames(all_db_utms, db_seq2frames)  # [#db_seq,2]
        self.queries_utms  = seq_utms_from_frames(all_q_utms,  q_seq2frames)   # [#q_seq,2]

        # --- 시퀀스 기준 positive 매칭 ---
        knn = NearestNeighbors(n_jobs=-1)
        knn.fit(self.database_utms)  # DB "시퀀스" 좌표
        self.hard_positives_per_query = knn.radius_neighbors(
            self.queries_utms, radius=pos_thresh, return_distance=False
        )

        if split == "train":
            knn = NearestNeighbors(n_jobs=-1)
            knn.fit(self.database_utms)
            self.soft_positives_per_query = knn.radius_neighbors(
                self.queries_utms, radius=neg_thresh, return_distance=False
            )

        # --- qIdx/pIdx는 이제 "시퀀스 인덱스" 기준 ---
        self.qIdx, self.pIdx, self.nonNegIdx = [], [], []
        self.q_without_pos = 0

        for q in tqdm(range(len(self.q_paths)), ncols=100, desc="Finding positives..."):
            pos_idxs = self.hard_positives_per_query[q]  # DB 시퀀스 인덱스들
            if len(pos_idxs) > 0:
                self.qIdx.append(q)
                self.pIdx.append(pos_idxs)
                if split == "train":
                    self.nonNegIdx.append(self.soft_positives_per_query[q])
            else:
                self.q_without_pos += 1

        self.qIdx = np.array(self.qIdx, dtype=np.int64)
        self.pIdx = np.array(self.pIdx, dtype=object)
        if split == "train":
            self.nonNegIdx = np.array(self.nonNegIdx, dtype=object)


    def __getitem__(self, index):
        seq_str = self.images_paths[index]
        frame_list = seq_str.split(",")

        imgs = []
        for abs_path in frame_list:
            im = Image.open(abs_path).convert("RGB")
            if self.base_transform is not None:
                im = self.base_transform(im)  # [3,H,W]
            else:
                im = transforms.ToTensor()(im)
            imgs.append(im)

        seq = torch.stack(imgs, dim=0)  # [T,3,H,W]
        return seq, index, index  # (seq, index, old_index) 형태 유지

    def __len__(self):
        return len(self.images_paths)

    def get_positives(self):
        return self.pIdx

    def __repr__(self):
        return f"<OxfordDataset: #DB={self.database_num}, #Queries={self.queries_num}>"

    def __cut_last_frame(self):
        for i, seq in enumerate(self.images_paths):
            self.images_paths[i] = ",".join(seq.split(",")[:-1])
        for i, seq in enumerate(self.db_paths):
            self.db_paths[i] = ",".join(seq.split(",")[:-1])
        for i, seq in enumerate(self.q_paths):
            self.q_paths[i] = ",".join(seq.split(",")[:-1])

# =============================================================
#  4) Oxford TrainDataset (Triplet 캐시 + Hard negative mining)
# =============================================================
class OxfordTrainSet(OxfordDataset):
    """
    __getitem__이 "한 쿼리당 [query, positive, neg1..negN]" 묶음을 반환하도록 확장.
    collate_fn이 기대하는 형태를 맞추기 위해 images는 [K*T,3,H,W]로 반환.
    """
    def __init__(
        self,
        *args,
        nNeg=10,
        cached_queries=1000,
        cached_negatives=1000,
        features_dim=8448,
        **kwargs
    ):
        super().__init__(*args, split="train", **kwargs)

        self.nNeg = int(nNeg)
        self.cached_queries = int(cached_queries)
        self.cached_negatives = int(cached_negatives)
        self.features_dim = int(features_dim)

        # triplet cache
        # 각 원소: [global_idx_query, global_idx_pos, global_idx_neg1..]
        self.triplets_global_indexes = None

        # 샘플링 대상 쿼리(필터된 쿼리 목록) 크기
        self._num_train_queries = self.num_queries

    def __len__(self):
        # 학습은 "쿼리 단위"로 도는 게 일반적
        return self._num_train_queries

    def _global_db_index(self, db_idx: int) -> int:
        # db는 images_paths의 앞부분
        return int(db_idx)

    def _global_query_index(self, q_pos_in_filtered: int) -> int:
        # filtered query list에서의 인덱스 -> images_paths에서의 global index
        # images_paths = [db... (database_num)] + [q_paths[qIdx[...]] ... (queries_num)]
        return int(self.database_num + q_pos_in_filtered)


    @torch.no_grad()
    def compute_triplets(self, model, device="cuda", batch_size=32, num_workers=8):
        model.eval()

        embed_ds = _OxfordEmbedDatasetView(self)
        loader = DataLoader(
            embed_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )

        all_desc = np.zeros((len(self.images_paths), self.features_dim), dtype=np.float32)

        ptr = 0
        for seq_batch, idx_batch in tqdm(loader, ncols=100, desc="Extracting descriptors..."):
            seq_batch = seq_batch.to(device, non_blocking=True)
            desc = model(seq_batch)
            if torch.is_tensor(desc):
                desc = desc.detach().float().cpu().numpy()
            b = desc.shape[0]
            all_desc[ptr:ptr+b] = desc
            ptr += b

        db_desc = all_desc[:self.database_num]  # [DB, D]
        q_desc  = all_desc[self.database_num:self.database_num+self.num_queries]  # [Q_filtered, D]

        faiss_index = faiss.IndexFlatL2(self.features_dim)
        faiss_index.add(db_desc)

        q_indices = np.random.permutation(self.num_queries)
        if self.cached_queries > 0:
            q_indices = q_indices[:min(self.cached_queries, len(q_indices))]

        triplets = []
        for q_pos_in_filtered in tqdm(q_indices, ncols=100, desc="Mining triplets..."):
            pos_db_candidates = self.pIdx[q_pos_in_filtered]
            if len(pos_db_candidates) == 0:
                continue

            # ✅ (A안) query index는 q_paths의 "원본 인덱스"로 저장해야 디버그가 ds.q_paths[q]로 바로 찍힘
            q_orig = int(self.qIdx[q_pos_in_filtered])  # <-- 핵심 변경

            pos_db = int(np.random.choice(pos_db_candidates))  # db_paths 기준
            topK = max(100, self.nNeg * 20)
            _, nn_db = faiss_index.search(q_desc[q_pos_in_filtered:q_pos_in_filtered+1], topK)
            nn_db = nn_db.reshape(-1).astype(np.int64)

            if hasattr(self, "nonNegIdx") and len(self.nonNegIdx) > 0:
                nonneg = set(map(int, self.nonNegIdx[q_pos_in_filtered]))
            else:
                nonneg = set(map(int, pos_db_candidates))

            hardpos = set(map(int, pos_db_candidates))
            banned = nonneg.union(hardpos)

            negs = []
            for db_i in nn_db:
                if int(db_i) in banned:
                    continue
                negs.append(int(db_i))
                if len(negs) >= self.nNeg:
                    break

            if len(negs) < self.nNeg:
                pool = np.setdiff1d(
                    np.arange(self.database_num),
                    np.array(list(banned), dtype=np.int64),
                    assume_unique=False
                )
                if len(pool) > 0:
                    extra = np.random.choice(
                        pool, size=(self.nNeg - len(negs)),
                        replace=(len(pool) < (self.nNeg - len(negs)))
                    )
                    negs.extend(list(map(int, extra)))

            negs = negs[:self.nNeg]

            # ✅ 저장 형식: [q(=q_paths 원본 idx), p(=db idx), neg... (db idx)]
            triplets.append([q_orig, pos_db] + list(map(int, negs)))

        if len(triplets) == 0:
            raise RuntimeError("No triplets mined. Check pos_thresh/neg_thresh or dataset formatting.")

        self.triplets_global_indexes = np.asarray(triplets, dtype=np.int64)
        logging.info(f"Triplets cached: {self.triplets_global_indexes.shape}")


    def __getitem__(self, index):
        if self.triplets_global_indexes is None:
            raise RuntimeError("triplets cache is empty. Call train_set.compute_triplets(model) before training.")

        # cache에서 1개 랜덤 샘플
        row = self.triplets_global_indexes[np.random.randint(0, len(self.triplets_global_indexes))]
        q_idx = int(row[0])           # ✅ q_paths 원본 인덱스
        p_idx = int(row[1])           # ✅ db_paths 인덱스
        neg_idxs = list(map(int, row[2:]))

        # load query/positive/negs
        def load_seq_from_paths(seq_str: str):
            frame_list = seq_str.split(",")
            imgs = []
            for abs_path in frame_list:
                im = Image.open(abs_path).convert("RGB")
                im = self.base_transform(im) if self.base_transform is not None else transforms.ToTensor()(im)
                imgs.append(im)
            return torch.stack(imgs, dim=0)  # [T,3,H,W]

        query    = load_seq_from_paths(self.q_paths[q_idx])
        positive = load_seq_from_paths(self.db_paths[p_idx])
        negatives = [load_seq_from_paths(self.db_paths[ni]) for ni in neg_idxs]

        seqs = torch.stack([query, positive] + negatives, dim=0)  # [K,T,3,H,W], K=2+nNeg(=12)

        # ✅ MSLS/Nordland 스타일: [nNeg,3] = [[0,1,2],[0,1,3],...]
        triplets_local = torch.tensor(
            [[0, 1, 2 + i] for i in range(len(neg_idxs))],
            dtype=torch.long
        )

        # ✅ 로컬 인덱스 규약 그대로 넘김 (디버그가 ds.q_paths[q] / ds.db_paths[p] 가능)
        triplets_global = torch.tensor([q_idx, p_idx] + neg_idxs, dtype=torch.long)  # [12]

        return seqs, triplets_local, triplets_global


class _OxfordEmbedDatasetView(data.Dataset):
    """
    OxfordTrainDataset/ OxfordDataset의 images_paths(=DB+filtered queries)를
    임베딩 추출용으로 순회하기 위한 뷰.
    """
    def __init__(self, oxford_dataset: OxfordDataset):
        self.ds = oxford_dataset

    def __len__(self):
        return len(self.ds.images_paths)

    def __getitem__(self, index):
        seq_str = self.ds.images_paths[index]
        frame_list = seq_str.split(",")

        imgs = []
        for abs_path in frame_list:
            im = Image.open(abs_path).convert("RGB")
            if self.ds.base_transform is not None:
                im = self.ds.base_transform(im)
            else:
                im = transforms.ToTensor()(im)
            imgs.append(im)

        seq = torch.stack(imgs, dim=0)  # [T,3,H,W]
        return seq, index

IMAGENET_MEAN_STD = {
    "mean": [0.485, 0.456, 0.406],
    "std":  [0.229, 0.224, 0.225],
}

class OxfordTrainDataset(pl.LightningDataModule):
    """
    사용자가 원하는 생성 형태:
        datamodule = OxfordTrainDataset(
            dataset_root="...",
            img_size=(224,224),
            seq_len=3,
            batch_size=8,
            num_workers=8,
            cached_queries=800,
            cached_negatives=8000,
            nNeg=10,
        )
    """

    def __init__(
        self,
        dataset_root=None,
        img_size=(224, 224),
        seq_len=3,
        batch_size=8,
        num_workers=8,
        cached_queries=800,
        cached_negatives=8000,
        nNeg=10,
        pos_thresh=10,
        neg_thresh=10,
        cut_last_frame=False,
        features_dim=8448,
        val_batch_size=32,
    ):
        super().__init__()
        self.dataset_root = dataset_root or os.environ.get("OXFORD_ROOT", "./data/Oxford_RobotCar")
        self.img_size = img_size
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cached_queries = cached_queries
        self.cached_negatives = cached_negatives
        self.nNeg = nNeg

        self.pos_thresh = pos_thresh
        self.neg_thresh = neg_thresh
        self.cut_last_frame = cut_last_frame
        self.features_dim = features_dim
        self.val_batch_size = val_batch_size

        self.train_tf = T.Compose([
            T.Resize(img_size, interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN_STD["mean"], std=IMAGENET_MEAN_STD["std"]),
        ])
        self.val_tf = T.Compose([
            T.Resize(img_size, interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN_STD["mean"], std=IMAGENET_MEAN_STD["std"]),
        ])

        self.train_set = None
        self.val_set = None

    def setup(self, stage=None):
        if stage in (None, "fit"):
            # Train: Triplet mining + cache를 쓰는 Dataset
            self.train_set = OxfordTrainSet(
                dataset_folder=self.dataset_root,     # OxfordTrainSet이 dataset_folder를 받는 전제
                base_transform=self.train_tf,
                seq_len=self.seq_len,
                pos_thresh=self.pos_thresh,
                neg_thresh=self.neg_thresh,
                cut_last_frame=self.cut_last_frame,
                nNeg=self.nNeg,
                cached_queries=self.cached_queries,
                cached_negatives=self.cached_negatives,
                features_dim=self.features_dim,
            )

            # Val: sequence retrieval 평가용 Base Dataset
            self.val_set = OxfordDataset(
                dataset_folder=self.dataset_root,
                split="val",
                base_transform=self.val_tf,
                seq_len=self.seq_len,
                pos_thresh=self.pos_thresh,
                neg_thresh=self.neg_thresh,
                cut_last_frame=self.cut_last_frame,
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_fn,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.val_batch_size,
            num_workers=max(1, self.num_workers // 2),
            shuffle=False,
            pin_memory=True,
        )
