# dataloaders/NordlandDataloaderSplit.py
import os
import re
import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import faiss
from tqdm import tqdm

from utils import RAMEfficient2DMatrix

def collate_fn(batch):
    """
    MSLS(A안) convention:
      - images: [K, T, 3, H, W] where K=2+nNeg
      - triplets_local_indexes: [nNeg, 3] with (0,1,2+i)
      - triplets_global_indexes: [K] where
          [0] is q_idx into q_paths,
          [1] is p_idx into db_paths,
          [2:] are neg idx into db_paths
    """
    imgs = torch.stack([e[0] for e in batch], dim=0)  # [B,K,T,3,H,W]
    if imgs.ndim != 6:
        raise ValueError(f"Expected 6D [B,K,T,3,H,W], got {imgs.shape}")

    B, K, T, C, H, W = imgs.shape
    images = imgs.reshape(B * K, T, C, H, W)  # [B*K,T,3,H,W]

    triplets_local = torch.stack([e[1] for e in batch], dim=0)  # [B,nNeg,3]
    if triplets_local.ndim != 3 or triplets_local.size(-1) != 3:
        raise ValueError(f"Expected triplets_local [B,nNeg,3], got {triplets_local.shape}")

    nNeg = triplets_local.size(1)
    if K != 2 + nNeg:
        raise ValueError(f"K mismatch: K={K} vs nNeg={nNeg} (expected K=2+nNeg)")

    offsets = (torch.arange(B, device=triplets_local.device) * K).view(B, 1, 1)
    triplets_local = (triplets_local + offsets).reshape(-1, 3)  # [B*nNeg,3]

    triplets_global = torch.stack([e[2] for e in batch], dim=0)  # [B,K]
    if triplets_global.ndim != 2 or triplets_global.size(1) != K:
        raise ValueError(f"Expected triplets_global [B,K={K}], got {triplets_global.shape}")

    return images, triplets_local, triplets_global


IMAGENET_MEAN_STD = {'mean': [0.485, 0.456, 0.406],
                     'std':  [0.229, 0.224, 0.225]}


def _extract_frame_id(path: str) -> int:
    # images-00001.png 같은 형태면 숫자만 뽑아서 1로 파싱됨
    name = os.path.basename(path)
    stem, _ = os.path.splitext(name)
    m = re.search(r"(\d+)", stem)
    if m is None:
        raise ValueError(f"Cannot parse frame id from: {path}")
    return int(m.group(1))


def compute_split_ranges(frame_ids: np.ndarray, ratios=(0.6, 0.2, 0.2)):
    """
    frame_ids: 전체 프레임 id 배열(정렬되어 있다고 가정)
    ratios: (train, val, test) 합이 1에 가까운 비율
    Returns: dict with inclusive ranges:
      {"train": (a,b), "val": (c,d), "test": (e,f)}
    """
    assert len(ratios) == 3
    r = np.array(ratios, dtype=np.float64)
    r = r / r.sum()

    min_id = int(frame_ids.min())
    max_id = int(frame_ids.max())
    N = max_id - min_id + 1

    n_train = int(np.floor(N * r[0]))
    n_val   = int(np.floor(N * r[1]))
    # test는 나머지

    train_a = min_id
    train_b = min_id + max(n_train - 1, 0)

    val_a = train_b + 1
    val_b = val_a + max(n_val - 1, 0)

    test_a = val_b + 1
    test_b = max_id

    # 혹시 비율/rounding 때문에 범위가 비거나 역전되면 보정
    if train_b < train_a: train_b = train_a
    if val_a > max_id: val_a = max_id
    if val_b < val_a: val_b = val_a
    if test_a > max_id: test_a = max_id
    if test_b < test_a: test_b = test_a

    return {"train": (train_a, train_b), "val": (val_a, val_b), "test": (test_a, test_b)}


def build_sequences_for_range(season_dir: str, seq_len: int, rep_range: tuple[int, int],
                              image_exts=(".png", ".jpg", ".jpeg")):
    """
    season_dir 아래에서 연속 프레임 시퀀스를 만들되,
    대표 frame id가 rep_range [a,b]에 속하는 시퀀스만 반환.
    Returns:
      seq_paths: list[str] (season/images-xxxxx.png,... 형태의 상대 경로)
      rep_ids: np.ndarray
    """
    files = []
    for f in os.listdir(season_dir):
        if f.lower().endswith(image_exts):
            p = os.path.join(season_dir, f)
            fid = _extract_frame_id(p)
            if fid < 176 or fid > 35609:
                continue
            files.append(p)
    if len(files) == 0:
        raise FileNotFoundError(f"No images in {season_dir}")

    files = sorted(files, key=_extract_frame_id)
    frame_ids = np.array([_extract_frame_id(p) for p in files], dtype=np.int64)

    half = seq_len // 2
    a, b = rep_range

    seq_paths = []
    rep_ids = []

    season_name = os.path.basename(season_dir.rstrip("/"))
    dataset_root = os.path.dirname(season_dir.rstrip("/"))  # dataset_root/season

    for i in range(half, len(files) - half):
        idx = np.arange(i - half, i + half + 1)
        ids = frame_ids[idx]
        if not (np.diff(ids) == 1).all():
            continue

        rep_id = int(frame_ids[i])
        if rep_id < a or rep_id > b:
            continue

        # dataset_root 기준 상대 경로: "summer/images-00001.png"
        rels = [os.path.join(season_name, os.path.basename(files[j])) for j in idx]
        seq_paths.append(",".join(rels))
        rep_ids.append(rep_id)

    return seq_paths, np.array(rep_ids, dtype=np.int64), frame_ids


class NordlandSplitBaseDataset(Dataset):
    def __init__(self, dataset_root: str, split: str,
                 base_transform=None, seq_len=3,
                 ref_season="summer", query_season="winter",
                 split_ratios=(0.6, 0.2, 0.2),
                 pos_tol: int = 2,              # ✅ 추가: ±pos_tol frames
                 drop_no_pos_queries: bool = True  # ✅ 추가: positive 없는 query 제거
                 ):
        super().__init__()
        assert split in ["train", "val", "test"]
        self.name = f"Nordland_{ref_season}_to_{query_season}_{split}"
        self.dataset_root = dataset_root
        self.seq_len = seq_len
        self.base_transform = base_transform
        self.split = split
        self.pos_tol = int(pos_tol)

        ref_dir = os.path.join(dataset_root, ref_season)
        qry_dir = os.path.join(dataset_root, query_season)
        if not os.path.isdir(ref_dir):
            raise FileNotFoundError(ref_dir)
        if not os.path.isdir(qry_dir):
            raise FileNotFoundError(qry_dir)

        # (너가 이미 넣은 fid 자르기 로직 유지)
        all_ref_files = sorted(
            [os.path.join(ref_dir, f) for f in os.listdir(ref_dir)
             if f.lower().endswith((".png", ".jpg", ".jpeg"))],
            key=_extract_frame_id
        )
        all_ref_files = [p for p in all_ref_files if 176 <= _extract_frame_id(p) <= 35609]
        if len(all_ref_files) == 0:
            raise FileNotFoundError(f"No images in {ref_dir}")

        all_ref_ids = np.array([_extract_frame_id(p) for p in all_ref_files], dtype=np.int64)
        self.split_ranges = compute_split_ranges(all_ref_ids, ratios=split_ratios)
        rep_range = self.split_ranges[split]  # (a,b)

        # split range에 해당하는 DB/Q 시퀀스 생성
        self.db_paths, self.db_rep_ids, _ = build_sequences_for_range(ref_dir, seq_len, rep_range)
        self.q_paths,  self.q_rep_ids,  _ = build_sequences_for_range(qry_dir, seq_len, rep_range)

        self.database_num = len(self.db_paths)

        # ✅ rep_id -> db index
        self.rep2db = {}
        for i, rid in enumerate(self.db_rep_ids.tolist()):
            self.rep2db.setdefault(int(rid), []).append(i)

        # ✅ positives: rid ± pos_tol 범위로 확장
        pIdx_list = []
        keep_q = []  # query 필터링용
        for qi, rid in enumerate(self.q_rep_ids.tolist()):
            rid = int(rid)
            pos = []
            for rr in range(rid - self.pos_tol, rid + self.pos_tol + 1):
                if rr in self.rep2db:
                    pos.extend(self.rep2db[rr])
            # unique + sorted
            pos = np.array(sorted(set(map(int, pos))), dtype=np.int64)

            if (not drop_no_pos_queries) or (pos.size > 0):
                keep_q.append(qi)
                pIdx_list.append(pos)

        # ✅ query 필터 적용 (length 불일치/인덱스 꼬임 방지)
        if drop_no_pos_queries:
            if len(keep_q) != len(self.q_paths):
                self.q_paths   = [self.q_paths[i] for i in keep_q]
                self.q_rep_ids = np.array([self.q_rep_ids[i] for i in keep_q], dtype=np.int64)

        self.pIdx = np.array(pIdx_list, dtype=object)

        self.queries_num = len(self.q_paths)
        assert len(self.pIdx) == self.queries_num, f"pIdx({len(self.pIdx)}) != queries_num({self.queries_num})"

        self.images_paths = self.db_paths + self.q_paths

        # ✅ qIdx는 이제 identity로 두면 됨 (q_paths 자체가 필터된 상태)
        self.qIdx = np.arange(self.queries_num, dtype=np.int64)

    def get_positives(self):
        return self.pIdx

    def __len__(self):
        return len(self.images_paths)

    def __getitem__(self, index: int):
        old_index = index
        if index >= self.database_num:
            q_index = index - self.database_num
            index = int(self.qIdx[q_index]) + self.database_num

        seq_rel_paths = self.images_paths[index].split(",")
        imgs = []
        for rel in seq_rel_paths:
            img = Image.open(os.path.join(self.dataset_root, rel)).convert("RGB")
            img = self.base_transform(img) if self.base_transform is not None else img
            imgs.append(img)

        img_t = torch.stack(imgs, dim=0)
        return img_t, index, old_index


class NordlandSplitTrainDataset(NordlandSplitBaseDataset):
    def __init__(self, dataset_root: str, split="train",
                 base_transform=None, seq_len=3,
                 ref_season="summer", query_season="winter",
                 split_ratios=(0.6,0.2,0.2),
                 infer_batch_size=8, n_gpus=1, features_dim=8448,
                 cached_queries=800, cached_negatives=8000, nNeg=10,
                 pos_tol: int = 2):   # ✅ 추가
        super().__init__(
            dataset_root=dataset_root, split=split,
            base_transform=base_transform, seq_len=seq_len,
            ref_season=ref_season, query_season=query_season,
            split_ratios=split_ratios,
            pos_tol=pos_tol,                # ✅ 전달
            drop_no_pos_queries=True        # ✅ 안전장치 유지 추천
        )

        self.cached_queries = min(cached_queries, self.queries_num)
        self.cached_negatives = min(cached_negatives, self.database_num)

        self.n_gpus = n_gpus
        self.num_workers = 2 * int(n_gpus)
        self.device = torch.device('cuda' if n_gpus > 0 else 'cpu')
        self.features_dim = features_dim
        self.bs = infer_batch_size
        self.nNeg = nNeg
        self.is_inference = False

        # Lightning이 DataLoader 만들 때 len()을 먼저 부르므로 항상 존재하게
        self.triplets_global_indexes = torch.empty((0, 2 + self.nNeg), dtype=torch.long)

        # ---- non-negative window (negative에서 제외할 범위) ----
        # 추천: k=2 또는 k=4 (seq_len=3이면 k=2부터)
        self.nonneg_tol = 4  # <-- 여기만 조절

        # rep_id -> db index 매핑 (base에서 rep2db를 self에 저장해뒀다면 그걸 씀)
        # 만약 base에서 self.rep2db가 없다면 여기서 만들어도 됨:
        # self.rep2db = {}
        # for i, rid in enumerate(self.db_rep_ids.tolist()):
        #     self.rep2db.setdefault(int(rid), []).append(i)

        self.nonNegIdx = []
        for q in range(self.queries_num):
            rid = int(self.q_rep_ids[q])  # query 대표 frame id
            nn = []
            for rr in range(rid - self.nonneg_tol, rid + self.nonneg_tol + 1):
                if rr in self.rep2db:
                    nn.extend(self.rep2db[rr])
            self.nonNegIdx.append(np.array(sorted(set(nn)), dtype=np.int64))

        self.nonNegIdx = np.array(self.nonNegIdx, dtype=object)

    def __len__(self):
        if self.is_inference:
            return super().__len__()
        return max(len(self.triplets_global_indexes), 1)

    def __getitem__(self, index: int):
        if self.is_inference:
            return super().__getitem__(index)

        if len(self.triplets_global_indexes) == 0:
            raise RuntimeError("Triplets not built. Call train_set.compute_triplets(model) before training starts.")

        # ✅ row: [q_idx (into q_paths), p_idx (into db_paths), neg... (into db_paths)]
        q_idx, p_idx, *neg_idxs = self.triplets_global_indexes[index].tolist()

        def load_seq_from_rel_csv(rel_csv: str):
            seq_rel_paths = rel_csv.split(",")
            imgs = []
            for rel in seq_rel_paths:
                img = Image.open(os.path.join(self.dataset_root, rel)).convert("RGB")
                img = self.base_transform(img) if self.base_transform is not None else img
                imgs.append(img)
            return torch.stack(imgs, dim=0)  # [T,3,H,W]

        query    = load_seq_from_rel_csv(self.q_paths[q_idx])
        positive = load_seq_from_rel_csv(self.db_paths[p_idx])
        negatives = [load_seq_from_rel_csv(self.db_paths[ni]) for ni in neg_idxs]

        images = torch.stack((query, positive, *negatives), dim=0)  # [K,T,3,H,W]

        nNeg = len(neg_idxs)
        triplets_local_indexes = torch.stack(
            [torch.tensor([0, 1, 2 + i], dtype=torch.long) for i in range(nNeg)],
            dim=0
        )  # [nNeg,3]

        # ✅ row 그대로 (typed index)
        return images, triplets_local_indexes, self.triplets_global_indexes[index]

    def compute_triplets(self, model):
        self.is_inference = True
        self._compute_triplets_partial(model)
        self.is_inference = False

    def _compute_cache(self, model, subset_ds, cache_shape):
        subset_dl = DataLoader(dataset=subset_ds,
                               num_workers=self.num_workers,
                               batch_size=self.bs,
                               shuffle=False,
                               pin_memory=(self.device.type == "cuda"))
        model = model.eval()
        cache = RAMEfficient2DMatrix(cache_shape, dtype=np.float32)

        with torch.no_grad():
            for images, indexes, _ in tqdm(subset_dl, ncols=100, desc="Nordland cache"):
                feats = model(images.to(self.device))
                cache[indexes.numpy()] = feats.detach().cpu().numpy()
        return cache

    def _compute_triplets_partial(self, model):
        triplets = []

        sampled_q  = np.random.choice(self.queries_num,   self.cached_queries,   replace=False).astype(np.int64)
        sampled_db = np.random.choice(self.database_num, self.cached_negatives, replace=False).astype(np.int64)

        # ✅ cache를 채울 subset은 global index(images_paths 기준)로 구성
        subset_global = list(sampled_db) + list(sampled_q + self.database_num)
        subset_ds = Subset(self, subset_global)

        # ✅ cache shape는 images_paths 기준이 안전
        cache = self._compute_cache(model, subset_ds, cache_shape=(len(self.images_paths), self.features_dim))

        # ✅ FAISS 후보풀은 sampled_db로 고정 (cache 미채움 row 접근 방지)
        db_pool = sampled_db
        db_feats = cache[db_pool]
        faiss_index = faiss.IndexFlatL2(self.features_dim)
        faiss_index.add(db_feats)

        for q in tqdm(sampled_q, ncols=100, desc="Nordland triplets"):
            pos_candidates = self.pIdx[q]  # DB local indices
            if len(pos_candidates) == 0:
                continue

            # (권장) exact rid 우선
            rid = int(self.q_rep_ids[q])
            exact = self.rep2db.get(rid, [])
            if len(exact) > 0:
                p = int(exact[0])  # 또는 random.choice(exact)
            else:
                # 없으면 tol window 중 하나 랜덤
                p = int(np.random.choice(pos_candidates))

            q_global = int(self.database_num + q)
            q_feat = cache[q_global]

            banned = set(map(int, pos_candidates))
            soft_pos = self.nonNegIdx[q]
            banned.update(map(int, soft_pos))

            topK = min(max(200, self.nNeg * 50), len(db_pool))
            _, nn = faiss_index.search(q_feat.reshape(1, -1), topK)
            nn = nn.reshape(-1)

            negs = []
            for j in nn:
                cand_db = int(db_pool[int(j)])  # DB local
                if cand_db in banned:
                    continue
                negs.append(cand_db)
                if len(negs) >= self.nNeg:
                    break

            if len(negs) < self.nNeg:
                pool_ok = np.array([x for x in db_pool.tolist() if int(x) not in banned], dtype=np.int64)
                if len(pool_ok) == 0:
                    pool_ok = db_pool
                extra = np.random.choice(pool_ok, size=(self.nNeg - len(negs)),
                                        replace=(len(pool_ok) < (self.nNeg - len(negs))))
                negs.extend(list(map(int, extra)))

            negs = negs[:self.nNeg]

            # ✅ 저장: typed index (q into q_paths, p/negs into db_paths)
            triplets.append([int(q), int(p)] + list(map(int, negs)))

        if len(triplets) == 0:
            raise RuntimeError("Triplet mining produced 0 triplets. Check positives/paths/split range.")
        self.triplets_global_indexes = torch.tensor(triplets, dtype=torch.long)

class NordlandSeqDataModuleSplit(pl.LightningDataModule):
    def __init__(self,
        dataset_root=None,
        img_size=(224,224),
        seq_len=3,
        batch_size=8,
        num_workers=8,
        cached_queries=800,
        cached_negatives=8000,
        nNeg=10,
        features_dim=8448,
        ref_season="summer",
        query_season="winter",
        split_ratios=(0.6, 0.2, 0.2),
    ):
        super().__init__()
        self.dataset_root = dataset_root or os.environ.get("NORDLAND_ROOT", "./data/Nordland_raw")
        self.img_size = img_size
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cached_queries = cached_queries
        self.cached_negatives = cached_negatives
        self.nNeg = nNeg
        self.features_dim = features_dim
        self.ref_season = ref_season
        self.query_season = query_season
        self.split_ratios = split_ratios

        self.train_tf = T.Compose([
            T.Resize(img_size, interpolation=T.InterpolationMode.BILINEAR),
            T.RandAugment(num_ops=2, interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN_STD['mean'], std=IMAGENET_MEAN_STD['std']),
        ])
        self.eval_tf = T.Compose([
            T.Resize(img_size, interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN_STD['mean'], std=IMAGENET_MEAN_STD['std']),
        ])

    def setup(self, stage):
        if stage == "fit":
            self.train_set = NordlandSplitTrainDataset(
                dataset_root=self.dataset_root,
                split="train",
                base_transform=self.train_tf,
                seq_len=self.seq_len,
                ref_season=self.ref_season,
                query_season=self.query_season,
                split_ratios=self.split_ratios,
                infer_batch_size=8,
                n_gpus=1,
                features_dim=self.features_dim,
                cached_queries=self.cached_queries,
                cached_negatives=self.cached_negatives,
                nNeg=self.nNeg,
            )

            self.val_set = NordlandSplitBaseDataset(
                dataset_root=self.dataset_root,
                split="val",
                base_transform=self.eval_tf,
                seq_len=self.seq_len,
                ref_season=self.ref_season,
                query_season=self.query_season,
                split_ratios=self.split_ratios,
            )

        if stage in ["test", "fit"]:
            self.test_set = NordlandSplitBaseDataset(
                dataset_root=self.dataset_root,
                split="test",
                base_transform=self.eval_tf,
                seq_len=self.seq_len,
                ref_season=self.ref_season,
                query_season=self.query_season,
                split_ratios=self.split_ratios,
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
            batch_size=32,
            num_workers=max(1, self.num_workers // 2),
            shuffle=False,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_set,
            batch_size=32,
            num_workers=max(1, self.num_workers // 2),
            shuffle=False,
            pin_memory=True,
        )
