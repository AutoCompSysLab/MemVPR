import numpy as np
import torch

from vpr_model import VPRModel


@torch.no_grad()
def bench_time_and_mem(model, make_inputs, iters=200, warmup=50, device="cuda"):
    model.eval().to(device)
    torch.backends.cudnn.benchmark = True

    # warmup
    for _ in range(warmup):
        x = make_inputs().to(device, non_blocking=True)
        _ = model(x)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats(device)

    starter = torch.cuda.Event(enable_timing=True)
    ender   = torch.cuda.Event(enable_timing=True)

    times = []
    for _ in range(iters):
        x = make_inputs().to(device, non_blocking=True)
        starter.record()
        _ = model(x)
        ender.record()
        torch.cuda.synchronize()
        times.append(starter.elapsed_time(ender))

    arr = np.array(times, dtype=np.float64)
    return {
        "time_mean_ms": float(arr.mean()),
        "time_p50_ms": float(np.percentile(arr, 50)),
        "time_p95_ms": float(np.percentile(arr, 95)),
        "time_std_ms": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "peak_alloc_MB": float(torch.cuda.max_memory_allocated(device)/(1024**2)),
        "peak_reserved_MB": float(torch.cuda.max_memory_reserved(device)/(1024**2)),
    }


class FnWrapper(torch.nn.Module):
    """Wrapper to invoke a bound model method as a callable module."""
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
    def forward(self, x):
        return self.fn(x)


if __name__ == "__main__":
    # Build model (DINOv2 SALAD + MemVPR)
    model = VPRModel(
        backbone_arch='dinov2_vitb14',
        backbone_config={'num_trainable_blocks': 4, 'return_token': True, 'norm_layer': True},

        agg_arch='SALAD',
        agg_config={'num_channels': 768, 'num_clusters': 64, 'cluster_dim': 128, 'token_dim': 256},

        mem_config={'size': 128, 'dim': 768, 'imp_rate': 0.8},
        memformer_config={'d': 768, 'n_heads': 8, 'drop_rate': 0.1},

        lr=3e-4, optimizer='adamw', weight_decay=1e-4, momentum=0.9,
        lr_sched='linear', lr_sched_args={'start_factor': 1, 'end_factor': 0.2, 'total_iters': 4000},

        loss_name='MultiSimilarityLoss',
        miner_name='MultiSimilarityMiner',
        miner_margin=0.1,
        faiss_gpu=False
    )

    B, T, H, W = 8, 3, 224, 224
    def make_inputs():
        return torch.randn(B, T, 3, H, W)

    # (A) Sequence forward: [B, T, 3, H, W] -> [B, D]
    stats_seq = bench_time_and_mem(model, make_inputs, iters=100, warmup=50)
    print("[seq_desc_forward (B,D)]", stats_seq)

    # (B) baseline framewise: [B,T,D]
    baseline_runner = FnWrapper(model.online_desc_baseline)
    stats_base = bench_time_and_mem(baseline_runner, make_inputs, iters=100, warmup=50)
    print("[baseline_online_framewise (B,T,D)]", stats_base)

    # (C) memvpr framewise: [B,T,D]
    memvpr_runner = FnWrapper(model.online_desc_memvpr)
    stats_mem = bench_time_and_mem(memvpr_runner, make_inputs, iters=100, warmup=50)
    print("[memvpr_online_framewise (B,T,D)]", stats_mem)