import argparse
import os
import sys

import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloaders.dataset import BaseDataset
from dataloaders.val.NordlandDataset import NordlandDataset
from dataloaders.val.OxfordDataset import OxfordDataset
from utils.validation import get_validation_recalls
from vpr_model import VPRModel

VAL_DATASETS = ['MSLS_seq', 'Nordland', 'Oxford']


def input_transform(image_size=None):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    ops = []
    if image_size:
        ops.append(T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR))
    ops.extend([T.ToTensor(), T.Normalize(mean=mean, std=std)])
    return T.Compose(ops)


def get_val_dataset(dataset_name, image_size=None, dataset_root=None, seq_len=3):
    dataset_name_l = dataset_name.lower()
    transform = input_transform(image_size=image_size)

    if 'nordland' in dataset_name_l:
        root = dataset_root or os.environ.get("NORDLAND_ROOT", "./data/Nordland_raw")
        ds = NordlandDataset(dataset_root=root, input_transform=transform, seq_len=seq_len)

    elif 'msls_seq' in dataset_name_l:
        root = dataset_root or os.environ.get("MSLS_ROOT", "./data/MSLS_vgt")
        ds = BaseDataset(
            cities='',
            dataset_folder=root,
            split="val",
            base_transform=transform,
            seq_len=seq_len,
        )
        ds.num_references = ds.database_num
        ds.num_queries = ds.queries_num
        ds.ground_truth = ds.get_positives()
        return ds, ds.num_references, ds.num_queries, ds.ground_truth

    elif 'oxford' in dataset_name_l:
        root = dataset_root or os.environ.get("OXFORD_ROOT", "./data/Oxford_RobotCar")
        ds = OxfordDataset(dataset_folder=root, split='test', base_transform=transform, seq_len=seq_len)

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Choose from {VAL_DATASETS}.")

    return ds, ds.num_references, ds.num_queries, ds.ground_truth


def get_descriptors(model, dataloader, device):
    descriptors = []
    use_amp = device.startswith("cuda")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Calculating descriptors...'):
            imgs = batch[0] if isinstance(batch, (list, tuple)) else batch
            imgs = imgs.to(device, non_blocking=True)
            if use_amp:
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    output = model(imgs).cpu()
            else:
                output = model(imgs).cpu()
            descriptors.append(output)

    return torch.cat(descriptors)


def load_model(ckpt_path, mem_size=128, mem_imp_rate=0.8, device='cuda'):
    model = VPRModel(
        backbone_arch='dinov2_vitb14',
        backbone_config={'num_trainable_blocks': 4, 'return_token': True, 'norm_layer': True},
        agg_arch='SALAD',
        agg_config={'num_channels': 768, 'num_clusters': 64, 'cluster_dim': 128, 'token_dim': 256},
        mem_config={'size': mem_size, 'dim': 768, 'imp_rate': mem_imp_rate},
        memformer_config={'d': 768, 'n_heads': 8, 'drop_rate': 0.1},
    )

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("missing keys:", missing[:20], "..." if len(missing) > 20 else "")
    print("unexpected keys:", unexpected[:20], "..." if len(unexpected) > 20 else "")
    print(f"#missing={len(missing)}  #unexpected={len(unexpected)}")

    model = model.eval().to(device)
    return model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained MemVPR checkpoint on sequential VPR benchmarks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to the model checkpoint")
    parser.add_argument(
        '--val_datasets',
        nargs='+',
        default=['MSLS_seq'],
        choices=VAL_DATASETS,
        help='Validation datasets to evaluate',
    )
    parser.add_argument(
        '--dataset_root',
        type=str,
        default=None,
        help='Dataset root override (used when evaluating a single dataset; otherwise uses MSLS_ROOT / NORDLAND_ROOT / OXFORD_ROOT).',
    )
    parser.add_argument('--seq_len', type=int, default=3, help='Sequence length T')
    parser.add_argument('--image_size', nargs='*', default=[224, 224], help='Image size (int or H W)')
    parser.add_argument('--batch_size', type=int, default=64, help='Evaluation batch size')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of dataloader workers')
    parser.add_argument('--mem_size', type=int, default=128, help='Token Memory capacity M')
    parser.add_argument('--mem_imp_rate', type=float, default=0.8, help='Relevance-novelty mixing coefficient alpha')
    parser.add_argument('--device', type=str, default='cuda', help='Device to run evaluation on')

    args = parser.parse_args()

    if args.image_size:
        if len(args.image_size) == 1:
            s = int(args.image_size[0])
            args.image_size = (s, s)
        elif len(args.image_size) == 2:
            args.image_size = (int(args.image_size[0]), int(args.image_size[1]))
        else:
            raise ValueError('Invalid --image_size: expected 1 or 2 integers.')
    else:
        args.image_size = None

    return args


if __name__ == '__main__':
    torch.backends.cudnn.benchmark = True
    args = parse_args()

    device = args.device if (torch.cuda.is_available() or not args.device.startswith("cuda")) else "cpu"
    model = load_model(args.ckpt_path, mem_size=args.mem_size, mem_imp_rate=args.mem_imp_rate, device=device)

    for val_name in args.val_datasets:
        val_dataset, num_references, num_queries, ground_truth = get_val_dataset(
            val_name,
            image_size=args.image_size,
            dataset_root=args.dataset_root if len(args.val_datasets) == 1 else None,
            seq_len=args.seq_len,
        )
        val_loader = DataLoader(
            val_dataset,
            num_workers=args.num_workers,
            batch_size=args.batch_size,
            shuffle=False,
            pin_memory=device.startswith("cuda"),
        )

        print(f'Evaluating on {val_name}')
        descriptors = get_descriptors(model, val_loader, device)
        print(f'Descriptor dimension: {descriptors.shape[1]}')

        r_list = descriptors[:num_references]
        q_list = descriptors[num_references:]
        print(f'References: {num_references} | Queries: {num_queries} | Total: {descriptors.shape[0]}')

        preds = get_validation_recalls(
            r_list=r_list,
            q_list=q_list,
            k_values=[1, 5, 10, 15, 20, 25],
            gt=ground_truth,
            print_results=True,
            dataset_name=val_name,
            faiss_gpu=False,
            testing=False,
        )

        sys.stdout.flush()
        if isinstance(preds, dict):
            print(f"====> {val_name} Results")
            for k, v in preds.items():
                print(f"R@{k}: {v:.4f}")

        del descriptors
        print('========> DONE!\n')
