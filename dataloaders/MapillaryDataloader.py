# dataloaders/MapillaryDataloader.py
import os
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torchvision import transforms as T

from dataloaders.dataset import TrainDataset, BaseDataset, collate_fn

IMAGENET_MEAN_STD = {'mean': [0.485, 0.456, 0.406],
                     'std':  [0.229, 0.224, 0.225]}

class SeqDataModule(pl.LightningDataModule):
    def __init__(self,
        dataset_root=None,
        train_cities="",
        img_size=(224,224),
        seq_len=3,
        batch_size=8,                 # batch = 8 'triplet bundles' (= 8*12 sequences)
        num_workers=8,
        cached_queries=1000,
        cached_negatives=1000,
        nNeg=10,
    ):
        super().__init__()
        self.dataset_root = dataset_root or os.environ.get("MSLS_ROOT", "./data/MSLS_vgt")
        self.train_cities = train_cities
        self.img_size = img_size
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cached_queries = cached_queries
        self.cached_negatives = cached_negatives
        self.nNeg = nNeg

        self.train_tf = T.Compose([
            T.Resize(img_size, interpolation=T.InterpolationMode.BILINEAR),
            T.RandAugment(num_ops=2, interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN_STD['mean'], std=IMAGENET_MEAN_STD['std']),
        ])
        self.val_tf = T.Compose([
            T.Resize(img_size, interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN_STD['mean'], std=IMAGENET_MEAN_STD['std']),
        ])

    def setup(self, stage):
        if stage == "fit":
            self.train_set = TrainDataset(
                cities=self.train_cities,
                dataset_folder=self.dataset_root,
                split="train",
                base_transform=self.train_tf,
                seq_len=self.seq_len,
                cached_queries=self.cached_queries,
                cached_negatives=self.cached_negatives,
                n_gpus=1,              # Change if using DDP
                features_dim=8448,      # Match model output dim (SALAD token_dim, etc.)
                img_shape=self.img_size[::-1],
                nNeg=self.nNeg,
            )
            # Create first triplet cache (can be called externally with backbone/wrapper ready)
            # self.train_set.compute_triplets(model)  # <- Needs to be called once before first epoch (handled by Trainer callback below)

            # validation: sequence evaluation
            self.val_set = BaseDataset(
                cities="",
                dataset_folder=self.dataset_root,
                split="val",
                base_transform=self.val_tf,
                seq_len=self.seq_len,
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_fn,     # Important!
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=32,             # Sequence-level batch (each item is [T,3,H,W])
            num_workers=max(1, self.num_workers//2),
            shuffle=False,
            pin_memory=True,
        )
