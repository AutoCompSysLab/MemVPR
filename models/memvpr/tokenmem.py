import torch
import torch.nn.functional as F
import math


class TokenMemory:
    def __init__(self,
                 size=48,
                 dim=256,
                 imp_rate=0.5,
                 decay_rate=math.log(0.9),
                 device="cuda"):
        self.size = size
        self.dim = dim
        self.device = device

        self.imp_rate = imp_rate
        self.decay_rate = decay_rate

        self.B = None
        self.mem_val = None
        self.mem_imp = None
        self.mem_time = None
        self.mem_xy = None
        self.mem_valid = None

        # debug / provenance
        self.mem_src_t = None    # [B, M]
        self.mem_src_idx = None  # [B, M]
        self.last_debug = None
        self.debug_enabled = False

    def set_debug(self, enabled=True):
        self.debug_enabled = bool(enabled)
        return self

    def reset(self, B, device=None):
        if device is None:
            device = self.device
        self.B = B

        self.mem_val = torch.zeros(B, self.size, self.dim, device=device)
        self.mem_imp = torch.zeros(B, self.size, device=device)
        self.mem_time = torch.zeros(B, self.size, device=device)
        self.mem_xy = torch.zeros(B, self.size, 2, device=device)
        self.mem_valid = torch.zeros(B, self.size, dtype=torch.bool, device=device)

        self.mem_src_t = torch.full((B, self.size), -1, dtype=torch.long, device=device)
        self.mem_src_idx = torch.full((B, self.size), -1, dtype=torch.long, device=device)

        self.last_debug = None

    @torch.no_grad()
    def update_mem(self, prev_val, cur_val, cur_feat, H, src_t=None):
        """
        prev_val: [B, N, D]
        cur_val : [B, N, D]
        cur_feat: [B, D] or [B,1,D]
        H: int
        src_t:
          - int or None
          - which frame the prev_val tokens came from
        """
        device = self.mem_val.device
        prev_val = prev_val.to(device)
        cur_val = cur_val.to(device)

        if cur_feat.ndim == 3:
            cur_feat = cur_feat.squeeze(1)
        cur_feat = cur_feat.to(device)

        B, N, D = prev_val.shape
        assert B == self.B, f"B mismatch: got {B}, expected {self.B}"
        assert D == self.dim, f"D mismatch: got {D}, expected {self.dim}"

        if src_t is None:
            src_t = 0
        if isinstance(src_t, int):
            src_t = torch.full((B, N), int(src_t), dtype=torch.long, device=device)
        elif torch.is_tensor(src_t):
            if src_t.ndim == 0:
                src_t = torch.full((B, N), int(src_t.item()), dtype=torch.long, device=device)
            elif src_t.ndim == 1:
                src_t = src_t.view(B, 1).expand(B, N).long().to(device)
            else:
                src_t = src_t.long().to(device)
        else:
            raise TypeError(f"Unsupported src_t type: {type(src_t)}")

        prev_idx = torch.arange(N, device=device, dtype=torch.long).view(1, N).expand(B, N)

        # 1) importance for prev tokens
        prev_imp = self._get_imp(cur_feat, prev_val)  # [B, N]

        # 2) positions of prev tokens
        prev_xy = self._get_pos(N, H, has_cls=False, device=device).unsqueeze(0).expand(B, -1, -1)

        M = self.size

        # existing memory + prev tokens
        cand_val = torch.cat([self.mem_val, prev_val], dim=1)                 # [B, M+N, D]
        cand_imp = torch.cat([self.mem_imp, prev_imp], dim=1)                 # [B, M+N]
        cand_time = torch.cat([self.mem_time, torch.zeros(B, N, device=device)], dim=1)
        cand_xy = torch.cat([self.mem_xy, prev_xy], dim=1)
        cand_valid = torch.cat([self.mem_valid, torch.ones(B, N, dtype=torch.bool, device=device)], dim=1)

        cand_src_t = torch.cat([self.mem_src_t, src_t], dim=1)                # [B, M+N]
        cand_src_idx = torch.cat([self.mem_src_idx, prev_idx], dim=1)         # [B, M+N]

        # similarity of candidates to current tokens
        cur_n = F.normalize(cur_val, dim=-1)               # [B,N,D]
        cand_n = F.normalize(cand_val, dim=-1)             # [B,M+N,D]
        sim = torch.bmm(cur_n, cand_n.transpose(1, 2))     # [B,N,M+N]
        sim_max = sim.max(dim=1).values                    # [B,M+N]

        decay = torch.exp(cand_time * self.decay_rate)
        score = (self.imp_rate * cand_imp + (1 - self.imp_rate) * (1 - sim_max)) * decay
        score = score.masked_fill(~cand_valid, float("-inf"))

        # debug values for appended prev tokens only
        novelty_prev = 1.0 - sim_max[:, M:]               # [B, N]
        score_prev = score[:, M:]                         # [B, N]

        topk = torch.topk(score, k=M, largest=True, dim=1).indices  # [B, M]

        idx_val = topk.unsqueeze(-1).expand(-1, -1, D)
        idx_xy = topk.unsqueeze(-1).expand(-1, -1, 2)

        self.mem_val = cand_val.gather(1, idx_val).detach()
        self.mem_imp = cand_imp.gather(1, topk).detach()
        self.mem_time = cand_time.gather(1, topk).detach() + 1
        self.mem_xy = cand_xy.gather(1, idx_xy).detach()
        self.mem_valid = torch.ones(B, M, dtype=torch.bool, device=device)

        self.mem_src_t = cand_src_t.gather(1, topk).detach()
        self.mem_src_idx = cand_src_idx.gather(1, topk).detach()

        if self.debug_enabled:
            # among selected memory slots, which came from current prev_val append block?
            selected_prev_idx = torch.full((B, M), -1, dtype=torch.long, device=device)
            is_from_prev = topk >= M
            selected_prev_idx[is_from_prev] = topk[is_from_prev] - M

            self.last_debug = {
                "H": int(H),
                "N": int(N),
                "prev_imp": prev_imp.detach().clone(),             # [B,N]
                "novelty_prev": novelty_prev.detach().clone(),     # [B,N]
                "score_prev": score_prev.detach().clone(),         # [B,N]
                "selected_prev_idx": selected_prev_idx.detach().clone(),  # [B,M]
                "mem_src_t": self.mem_src_t.detach().clone(),      # [B,M]
                "mem_src_idx": self.mem_src_idx.detach().clone(),  # [B,M]
            }
        else:
            self.last_debug = None

    def get(self):
        return self.mem_val, self.mem_time, self.mem_xy

    def _get_pos(self, N, H, has_cls=True, device="cuda"):
        if has_cls:
            N = N - 1
        assert N % H == 0, f"N ({N}) must be divisible by H ({H})"
        W = N // H

        u = (torch.arange(W, device=device) + 0.5) / W
        v = (torch.arange(H, device=device) + 0.5) / H
        u, v = torch.meshgrid(u, v, indexing='xy')
        u, v = u.reshape(-1), v.reshape(-1)
        coords = torch.stack([u, v], dim=-1)

        if has_cls:
            cls_pos = torch.zeros(1, 2, device=device)
            coords = torch.cat([cls_pos, coords], dim=0)

        return coords

    def _get_imp(self, Q, K):
        Qn = F.normalize(Q, dim=-1)            # [B,D]
        Kn = F.normalize(K, dim=-1)            # [B,N,D]
        attn = torch.bmm(Qn.unsqueeze(1), Kn.transpose(1, 2)).squeeze(1)  # [B,N]
        return attn