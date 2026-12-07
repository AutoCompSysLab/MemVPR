import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MemFormer(nn.Module):
    def __init__(self, d=768, n_heads=8, drop_rate=0.2):
        super().__init__()
        self.d = d
        self.n_heads = n_heads

        self.ln_q  = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d)
        self.attn_layer = nn.MultiheadAttention(
            d, n_heads, dropout=drop_rate, batch_first=True
        )
        self.ffn_ln = nn.LayerNorm(d)
        self.feed_forward = nn.Sequential(
            nn.Linear(d, d * 4),
            nn.GELU(),
            nn.Linear(d * 4, d),
            nn.Dropout(drop_rate),
        )

        self.mem_dropout = nn.Dropout(drop_rate)
        self.ln_out = nn.LayerNorm(d)

        # [Modification] 1. Define layers: d-dimensional input -> d-dimensional gate value (Token-wise / Channel-wise)
        self.gate_net_attn = nn.Sequential(
            nn.Linear(d, d),
            nn.Sigmoid()
        )
        
        self.gate_net_ffn = nn.Sequential(
            nn.Linear(d, d),
            nn.Sigmoid()
        )
        
        # Gate initialization
        nn.init.constant_(self.gate_net_attn[0].bias, -2.0)
        nn.init.constant_(self.gate_net_ffn[0].bias, -2.0)
        nn.init.zeros_(self.gate_net_attn[0].weight)
        nn.init.zeros_(self.gate_net_ffn[0].weight)

        nn.init.zeros_(self.attn_layer.out_proj.weight)
        nn.init.zeros_(self.attn_layer.out_proj.bias)

        nn.init.zeros_(self.feed_forward[2].weight)
        nn.init.zeros_(self.feed_forward[2].bias)

    def forward(self, cur_token, token_mem, H=16):
        """
        cur_token: [B, L, d]  (L = 1 + Npatch)
        token_mem.get() -> (prev_KV, prev_t, prev_xy)
          prev_KV: [B, M, d]
          prev_t : [B, M]
          prev_xy: [B, M, 2]
        returns:
          enh_cls  : [B, d]
          enh_tokens: [B, L-1, d]
        """
        assert cur_token.ndim == 3, f"cur_token must be [B,L,d], got {cur_token.shape}"
        B, L, d = cur_token.shape
        device = cur_token.device

        # current positions/time
        cur_t  = torch.zeros(B, L, device=device)                # [B,L]
        cur_xy = self._get_pos(L, H=H, has_cls=True, device=device)  # [L,2]
        cur_xy = cur_xy.unsqueeze(0).expand(B, -1, -1)           # [B,L,2]

        prev_KV, prev_t, prev_xy = token_mem.get()               # batched
        # detach to match your original behavior
        prev_KV = prev_KV.detach()
        prev_t  = prev_t.detach()
        prev_xy = prev_xy.detach()

        # concat memory + current tokens
        KV = torch.cat([prev_KV, cur_token], dim=1)              # [B, M+L, d]
        t  = torch.cat([prev_t,  cur_t],     dim=1)              # [B, M+L]
        xy = torch.cat([prev_xy, cur_xy],    dim=1)              # [B, M+L, 2]

        # positional embedding
        KV = self._pos_embedding_batched(KV, xy, t, xy_scale=0.1, t_scale=0.1)
        Q_orig = KV[:, -L:, :]                                   # [B,L,d]

        Q   = self.ln_q(Q_orig)                                  # [B,L,d]
        KVn = self.ln_kv(KV)                                     # [B,K,d] where K=M+L

        out, _ = self.attn_layer(Q, KVn, KVn)                    # [B,L,d]

        g_attn = self.gate_net_attn(out)   # [B,L,d], already contains sigmoid
        out = cur_token + g_attn * out

        tmp = self.feed_forward(self.ffn_ln(out))
        g_ffn = self.gate_net_ffn(tmp)
        out = out + g_ffn * tmp
        #out = self.ln_out(out)

        # return CLS and patch tokens
        enh_cls = out[:, 0, :]                                   # [B,d]
        enh_tokens = out[:, 1:, :]                               # [B,L-1,d]

        self.dbg_gate_attn_mean = g_attn.detach().mean()
        self.dbg_gate_attn_std  = g_attn.detach().std()
        self.dbg_gate_attn_sat0 = (g_attn.detach() < 0.05).float().mean()
        self.dbg_gate_attn_sat1 = (g_attn.detach() > 0.95).float().mean()

        self.dbg_gate_ffn_mean = g_ffn.detach().mean()
        self.dbg_gate_ffn_std  = g_ffn.detach().std()
        self.dbg_gate_ffn_sat0 = (g_ffn.detach() < 0.05).float().mean()
        self.dbg_gate_ffn_sat1 = (g_ffn.detach() > 0.95).float().mean()

        return enh_cls, enh_tokens

    def _pos_embedding_batched(self, V, xy, t, xy_scale=0.0, t_scale=0.1):
        """
        V : [B, L, d]
        xy: [B, L, 2]
        t : [B, L]
        """
        B, L, d = V.shape
        device, dtype = V.device, V.dtype

        Fxy = max(4, d // 32)
        Ft  = max(4, d // 64)

        freq_xy = (2.0 ** torch.arange(Fxy, device=device, dtype=dtype)) * math.pi  # [Fxy]
        freq_t  = (2.0 ** torch.arange(Ft,  device=device, dtype=dtype)) * math.pi  # [Ft]

        def fe1d(x, freq):
            # x: [B,L] ; freq: [F]
            x = x.unsqueeze(-1) * freq                            # [B,L,F]
            return torch.cat([torch.sin(x), torch.cos(x)], dim=-1) # [B,L,2F]

        u_ff = fe1d(xy[..., 0], freq_xy)                           # [B,L,2Fxy]
        v_ff = fe1d(xy[..., 1], freq_xy)                           # [B,L,2Fxy]
        pos_emb_xy = torch.cat([u_ff, v_ff], dim=-1) * xy_scale    # [B,L,4Fxy]

        if t is None:
            pos_emb_t = torch.zeros(B, L, 0, device=device, dtype=dtype)
        else:
            t_ff = fe1d(t / 16.0, freq_t)                          # [B,L,2Ft]
            pos_emb_t = t_ff * t_scale

        pos = torch.cat([pos_emb_xy, pos_emb_t], dim=-1)           # [B,L,P]
        P = pos.size(-1)
        if P == 0:
            return V

        rep = (d + P - 1) // P
        pos_d = pos.repeat(1, 1, rep)[..., :d]                     # [B,L,d]
        return V + pos_d

    def _get_pos(self, N, H, has_cls=True, device="cuda"):
        if has_cls:
            N = N - 1
        assert N % H == 0, f"N ({N}) must be divisible by H ({H})"
        W = N // H

        u = (torch.arange(W, device=device) + 0.5) / W
        v = (torch.arange(H, device=device) + 0.5) / H
        u, v = torch.meshgrid(u, v, indexing='xy')
        u, v = u.reshape(-1), v.reshape(-1)
        coords = torch.stack([u, v], dim=-1)                        # [H*W,2]

        if has_cls:
            cls_pos = torch.zeros(1, 2, device=device)
            coords = torch.cat([cls_pos, coords], dim=0)            # [H*W+1,2]
        return coords
