import pytorch_lightning as pl
import torch

from vpr_model import VPRModel
from dataloaders.MapillaryDataloader import SeqDataModule
from dataloaders.NordlandDataloader import NordlandSeqDataModuleSplit
from dataloaders.OxfordDataloader import OxfordTrainDataset

import random
import os
import numpy as np

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    
seed_everything(0)

class DebugTripletFilenameCallback(pl.Callback):
    def __init__(self):
        self.done = False

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self.done:
            return
        if trainer.global_rank != 0:
            return

        self.done = True
        pl_module.debug_print_triplet_filenames(
            trainer,
            batch,
            max_triplets=1,   # Viewing one is enough
            max_negs=3,
        )


# 1) Cache Build Callback: Generate triplet cache before training begins
class BuildTripletsCallback(pl.Callback):
    def on_fit_start(self, trainer, pl_module):
        dm = trainer.datamodule
        # Cache for the first time only
        dm.train_set.compute_triplets(pl_module)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Train DINOv2 SALAD with MemVPR")
    parser.add_argument("--dataset", type=str, default="Ox", choices=["MSLS", "Nord", "Ox"], help="Dataset to train/evaluate on")
    parser.add_argument("--dataset_root", type=str, default="", help="Path to the dataset root (falls back to MSLS_ROOT / NORDLAND_ROOT / OXFORD_ROOT env vars).")
    parser.add_argument("--ckpt_path", type=str, default="weights/dino_salad.ckpt", help="Path to the pretrained checkpoint to load")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for training")
    parser.add_argument("--seq_len", type=int, default=3, help="Sequence length")
    parser.add_argument("--mem_size", type=int, default=128, help="Token Memory capacity M")
    parser.add_argument("--imp_rate", type=float, default=0.8, help="Relevance-novelty mixing coefficient alpha")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of dataloader workers")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--max_epochs", type=int, default=200, help="Maximum number of epochs to train")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--save_dir", type=str, default="./logs_seq/", help="Root directory for logs and checkpoints")
    args = parser.parse_args()

    seed_everything(args.seed)
    dataset = args.dataset

    if dataset == "MSLS":
        dataset_root = args.dataset_root or os.environ.get("MSLS_ROOT", "./data/MSLS_vgt")
        datamodule = SeqDataModule(
            dataset_root=dataset_root,
            train_cities="",
            img_size=(224, 224),
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            cached_queries=800,
            cached_negatives=8000,
            nNeg=10,
        )
    
    elif dataset == "Nord":
        dataset_root = args.dataset_root or os.environ.get("NORDLAND_ROOT", "./data/Nordland_raw")
        datamodule = NordlandSeqDataModuleSplit(
            dataset_root=dataset_root,
            img_size=(224,224),
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            cached_queries=800,
            cached_negatives=8000,
            nNeg=10,
            features_dim=8448,
            ref_season="summer",
            query_season="winter",
            split_ratios=(0.6,0.2,0.2),
        )
    
    elif dataset == "Ox":
        dataset_root = args.dataset_root or os.environ.get("OXFORD_ROOT", "./data/Oxford_RobotCar")
        datamodule = OxfordTrainDataset(
            dataset_root=dataset_root,
            img_size=(224, 224),
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            cached_queries=800,
            cached_negatives=8000,
            nNeg=10,
        )
    
    else:
        raise NotImplementedError

    model = VPRModel(
        # ---- Encoder
        backbone_arch='dinov2_vitb14',
        backbone_config={
            'num_trainable_blocks': 4,
            'return_token': True,
            'norm_layer': True,
        },
        # ---- Aggregator
        agg_arch='SALAD',
        agg_config={
            'num_channels': 768,
            'num_clusters': 64,
            'cluster_dim': 128,
            'token_dim': 256,
        },
        # ---- MemVPR
        mem_config={'size': args.mem_size, 'dim': 768, 'imp_rate': args.imp_rate},
        memformer_config={'d': 768, 'n_heads': 8, 'drop_rate': 0.1},

        # ---- Optim
        lr=args.lr,
        optimizer='adamw',
        weight_decay=1e-4,
        momentum=0.9,
        lr_sched='linear',
        lr_sched_args={'start_factor': 1, 'end_factor': 0.2, 'total_iters': 100000},

        # ---- Loss
        loss_name='MultiSimilarityLoss',
        miner_name='MultiSimilarityMiner',    
        miner_margin=0.1,
        faiss_gpu=False
    )

    ckpt_path = args.ckpt_path

    ckpt = torch.load(ckpt_path, map_location='cpu')
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("missing keys:", missing)
    print("unexpected keys:", unexpected)
    print(f"Loaded model from {ckpt_path} Successfully!")

    monitor_dict = {"MSLS": "val_0", "Nord": "Nordland_summer_to_winter_val", "Ox": "oxford_val"}
    metric_prefix = monitor_dict[dataset] 

    checkpoint_cb = pl.callbacks.ModelCheckpoint(
        monitor=metric_prefix + '/R1',  #Nordland_summer_to_winter_val  oxford_val  msls_val
        filename = (
            f"memvpr_{dataset}_{{epoch:02d}}_"
            f"R1[{{{metric_prefix}/R1:.4f}}]_"
            f"R5[{{{metric_prefix}/R5:.4f}}]"
        ),
        auto_insert_metric_name=False,
        save_weights_only=True,
        save_top_k=3,
        save_last=True,
        mode='max'
    )

    trainer = pl.Trainer(
        accelerator='gpu',
        devices=1,
        default_root_dir=args.save_dir,
        num_nodes=1,
        num_sanity_val_steps=0,
        precision='16-mixed',
        max_epochs=args.max_epochs,
        check_val_every_n_epoch=1,
        callbacks=[checkpoint_cb, BuildTripletsCallback(), DebugTripletFilenameCallback()],
        reload_dataloaders_every_n_epochs=1,
        log_every_n_steps=20,
        gradient_clip_val=10.0,
    )

    trainer.fit(model=model, datamodule=datamodule)