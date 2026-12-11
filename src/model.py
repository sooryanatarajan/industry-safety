"""ST-GCN + temporal Transformer with two output heads.

Input  [B, 3, T=30, V=15]
Head A: REBA score (1-15) and 4 risk-tier logits.
Head B: next-frame joints [B, 3, T, V] (frame t -> t+1) and L5/S1 torque.

Temporal convolutions and attention are causal, so the next-frame head cannot
peek at the frame it is predicting.
"""
import torch
from torch import nn

from . import skeleton as sk


def adjacency_matrix():
    """Symmetric 15x15 bone adjacency (no self loops)."""
    a = torch.zeros(sk.NUM_JOINTS, sk.NUM_JOINTS)
    for p, c in sk.BONES:
        a[p, c] = a[c, p] = 1.0
    return a


def partitioned_adjacency():
    """[3, V, V]: self, from parent, from children (each row-normalised)."""
    v = sk.NUM_JOINTS
    from_parent, from_child = torch.zeros(v, v), torch.zeros(v, v)
    for p, c in sk.BONES:
        from_parent[c, p] = 1.0
        from_child[p, c] = 1.0
    parts = [torch.eye(v), from_parent, from_child]
    return torch.stack([m / m.sum(1, keepdim=True).clamp(min=1.0) for m in parts])


class STGCNBlock(nn.Module):
    def __init__(self, c_in, c_out, t_kernel=9, dropout=0.1):
        super().__init__()
        self.register_buffer("A", partitioned_adjacency())
        self.edge_weight = nn.Parameter(torch.ones_like(self.A))
        self.spatial = nn.Conv2d(c_in, c_out * 3, 1)
        self.bn_s = nn.BatchNorm2d(c_out)
        self.pad = t_kernel - 1
        self.temporal = nn.Conv2d(c_out, c_out, (t_kernel, 1))
        self.bn_t = nn.BatchNorm2d(c_out)
        self.drop = nn.Dropout(dropout)
        self.residual = (nn.Identity() if c_in == c_out else
                         nn.Sequential(nn.Conv2d(c_in, c_out, 1), nn.BatchNorm2d(c_out)))
        self.act = nn.ReLU()

    def forward(self, x):                                  # [B,C,T,V]
        b, _, t, v = x.shape
        y = self.spatial(x).view(b, 3, -1, t, v)
        y = torch.einsum("bkctw,kvw->bctv", y, self.A * self.edge_weight)
        y = self.act(self.bn_s(y))
        y = nn.functional.pad(y, (0, 0, self.pad, 0))      # pad the past only
        y = self.drop(self.bn_t(self.temporal(y)))
        return self.act(y + self.residual(x))


class ErgoSenseNet(nn.Module):
    def __init__(self, d_model=128, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(3 * sk.NUM_JOINTS)
        self.gcn = nn.ModuleList([
            STGCNBlock(3, 64, dropout=dropout),
            STGCNBlock(64, 64, dropout=dropout),
            STGCNBlock(64, d_model, dropout=dropout),
        ])
        self.frame_proj = nn.Linear(d_model * sk.NUM_JOINTS, d_model)
        self.pos = nn.Parameter(torch.randn(1, sk.WINDOW, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, d_model * 2, dropout,
                                           activation="gelu", batch_first=True,
                                           norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.register_buffer("causal_mask", torch.triu(
            torch.ones(sk.WINDOW, sk.WINDOW, dtype=torch.bool), diagonal=1))

        self.score_head = nn.Sequential(nn.Linear(d_model * 2, 128), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(128, 1))
        self.tier_head = nn.Sequential(nn.Linear(d_model * 2, 64), nn.GELU(),
                                       nn.Linear(64, 4))
        self.pose_head = nn.Sequential(nn.Conv2d(d_model * 2, 64, 1), nn.GELU(),
                                       nn.Conv2d(64, 3, 1))
        nn.init.normal_(self.pose_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.pose_head[-1].bias)
        self.torque_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        b, c, t, v = x.shape
        h = self.input_bn(x.permute(0, 1, 3, 2).reshape(b, c * v, t))
        h = h.reshape(b, c, v, t).permute(0, 1, 3, 2)
        for block in self.gcn:
            h = block(h)                                    # [B,D,T,V]
        frames = self.frame_proj(h.permute(0, 2, 1, 3).reshape(b, t, -1))
        z = self.transformer(frames + self.pos[:, :t],
                             mask=self.causal_mask[:t, :t])  # [B,T,D]
        pooled = torch.cat([z.mean(1), z[:, -1]], dim=-1)
        context = z.permute(0, 2, 1).unsqueeze(-1).expand(-1, -1, -1, v)
        delta = self.pose_head(torch.cat([h, context], dim=1))
        return {
            "score": 1.0 + 14.0 * torch.sigmoid(self.score_head(pooled)).squeeze(-1),
            "tier_logits": self.tier_head(pooled),
            "next_pose": x + delta,                         # residual motion
            # Units of 100 Nm.
            "torque": nn.functional.softplus(self.torque_head(z[:, -1])).squeeze(-1),
        }
