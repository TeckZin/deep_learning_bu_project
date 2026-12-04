"""PointRend-style reads of uncertain pixels inside step().

The early reader pools point evidence from the incoming mask into patch tokens. After the dense update, the late
head reads the core's output tokens, frozen encoder features, image CNN features, a local RGB window, and the
updated memory at its selected pixels. A small MLP predicts a logit correction for each selected pixel.

Why it can make later steps matter: the dense path sees the image only through per-patch averages (core) and a
small local conv stack (head). The point set depends on y_t, so it changes as earlier steps settle pixels, and the
budget stops step 1 from handling every uncertain pixel at once.

Inside the loop only (TA ruling 2026-11-18: any CNN/reader of the image inside step() is fine).
    training:  n = budget * H * W points: beta*n most uncertain of oversample*n random candidates, the rest uniform
    inference: the n most uncertain pixels (deterministic)
"""
import torch
from torch import nn
from torch.nn import functional as F


def select_points(logits, n, training, oversample=3, beta=0.75):
    """Flat pixel indices [B, n] to refine, by smallest |logit| (PointRend's sampling when training)."""
    B, _, H, W = logits.shape
    hw = H * W
    n = max(1, min(n, hw))
    score = logits.detach().float().abs().reshape(B, hw)
    if not training:
        return score.topk(n, dim=1, largest=False).indices
    k = int(round(beta * n))
    cand = torch.randint(hw, (B, max(oversample * n, k)), device=logits.device)
    pick = score.gather(1, cand).topk(k, dim=1, largest=False).indices
    uncertain = cand.gather(1, pick)
    uniform = torch.randint(hw, (B, n - k), device=logits.device)
    return torch.cat([uncertain, uniform], dim=1)


def sample_at(maps, idx, H, W):
    """Bilinear sample maps [B, C, h, w] (covering the same extent as the H x W image) at flat pixel idx -> [B, n, C]."""
    rows, cols = idx // W, idx % W
    gx = (cols.to(maps.dtype) + 0.5) / W * 2 - 1
    gy = (rows.to(maps.dtype) + 0.5) / H * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)[:, None]                         # [B, 1, n, 2]
    out = F.grid_sample(maps, grid, mode="bilinear", align_corners=False)  # [B, C, 1, n]
    return out[:, :, 0].transpose(1, 2)


def gather_at(maps, idx):
    """Exact values of full-res maps [B, C, H, W] at flat pixel idx -> [B, n, C]."""
    B, C = maps.shape[:2]
    flat = maps.reshape(B, C, -1)
    return flat.gather(2, idx[:, None].expand(B, C, idx.shape[1])).transpose(1, 2)


def gather_window(image, idx, size):
    """size x size window of image [B, 3, H, W] around each flat pixel idx (edge-replicated) -> [B, n, 3*size*size]."""
    B, C, H, W = image.shape
    r = size // 2
    padded = F.pad(image, (r, r, r, r), mode="replicate").reshape(B, C, -1)
    Wp = W + 2 * r
    rows, cols = idx // W + r, idx % W + r                                  # in padded coordinates
    d = torch.arange(-r, r + 1, device=idx.device)
    offs = (d[:, None] * Wp + d[None, :]).reshape(-1)                       # [size*size]
    where = (rows * Wp + cols)[:, :, None] + offs                           # [B, n, size*size]
    n = idx.shape[1]
    vals = padded.gather(2, where.reshape(B, 1, -1).expand(B, C, n * size * size))
    return vals.reshape(B, C, n, size * size).permute(0, 2, 1, 3).reshape(B, n, C * size * size)


def point_mlp(c_in, cfg):
    """Build a per-point feature encoder for either head."""
    if cfg.patch < 1 or cfg.patch % 2 == 0:
        raise ValueError(f"point.patch must be positive and odd, got {cfg.patch}")
    if not 0 < cfg.budget <= 1 or not 0 <= cfg.beta <= 1 or cfg.oversample < 1 or cfg.layers < 2:
        raise ValueError("point: need 0 < budget <= 1, 0 <= beta <= 1, oversample >= 1, layers >= 2")
    layers, c = [nn.LayerNorm(c_in)], c_in
    for _ in range(cfg.layers - 1):
        layers += [nn.Linear(c, cfg.hidden), nn.GELU()]
        c = cfg.hidden
    return nn.Sequential(*layers)


class EarlyPointReader(nn.Module):
    """Read point features from the incoming mask and produce a residual for each patch token."""

    def __init__(self, d, c_x, c_edges, cz, patch, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch = patch
        self.x_norm = nn.LayerNorm(c_x)
        c_in = c_x + c_edges + cz + 3 * cfg.patch ** 2 + 4  # logit, probability, and x/y offset
        self.mlp = point_mlp(c_in, cfg)
        self.project = nn.Linear(cfg.hidden + 1, d, bias=False)  # extra input is the number of points
        nn.init.zeros_(self.project.weight)

    def forward(self, logits, h, w, x, edges, image, z):
        B, _, H, W = logits.shape
        # The tokenizer drops incomplete edge patches on odd-sized inputs.
        covered_h, covered_w = h * self.patch, w * self.patch
        idx = select_points(logits[..., :covered_h, :covered_w], int(self.cfg.budget * covered_h * covered_w),
                            self.training, self.cfg.oversample, self.cfg.beta)
        rows, cols = idx // covered_w, idx % covered_w
        patch_idx = (rows // self.patch) * w + cols // self.patch
        idx = rows * W + cols
        offsets = (torch.stack([cols % self.patch, rows % self.patch], dim=-1) + 0.5) * (2 / self.patch) - 1
        y_pts = gather_at(logits, idx)
        parts = [self.x_norm(sample_at(x, idx, H, W)), gather_at(edges, idx), sample_at(z, idx, H, W),
                 gather_window(image, idx, self.cfg.patch), y_pts / 10, y_pts.sigmoid(), offsets]
        embeddings = self.mlp(torch.cat(parts, dim=-1).to(self.project.weight.dtype))

        # Accumulate in at least float32 so averages and counts stay accurate under autocast.
        pooled_dtype = torch.promote_types(embeddings.dtype, torch.float32)
        sums = embeddings.new_zeros((B, h * w, self.cfg.hidden), dtype=pooled_dtype)
        sums.scatter_add_(1, patch_idx[..., None].expand_as(embeddings), embeddings.to(pooled_dtype))
        counts = sums.new_zeros((B, h * w, 1))
        counts.scatter_add_(1, patch_idx[..., None], sums.new_ones((*idx.shape, 1)))
        pooled = torch.cat([sums / counts.clamp_min(1), counts], dim=-1)
        return self.project(pooled.to(self.project.weight.dtype))


class PointHead(nn.Module):
    """(y after the dense update, core tokens, x, E, image, z_t+1) -> y with a budget of pixels corrected."""

    def __init__(self, d, c_x, c_edges, cz, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_norm = nn.LayerNorm(d)
        self.x_norm = nn.LayerNorm(c_x)
        c_in = d + c_x + c_edges + cz + 3 * cfg.patch ** 2 + 2
        mlp = point_mlp(c_in, cfg)
        self.out = nn.Linear(cfg.hidden, 1)
        nn.init.zeros_(self.out.weight)                 # starts as the identity: the model is unchanged at init
        nn.init.zeros_(self.out.bias)
        self.mlp = mlp

    def forward(self, logits, tokens, h, w, x, edges, image, z):
        B, _, H, W = logits.shape
        idx = select_points(logits, int(self.cfg.budget * H * W), self.training, self.cfg.oversample,
                            self.cfg.beta)
        dt = tokens.dtype
        tok_map = self.tok_norm(tokens).transpose(1, 2).reshape(B, -1, h, w)
        y_pts = gather_at(logits, idx)                                           # [B, n, 1]
        parts = [sample_at(tok_map, idx, H, W),
                 self.x_norm(sample_at(x.to(dt), idx, H, W)),
                 gather_at(edges.to(dt), idx) if edges is not None else None,
                 sample_at(z.to(dt), idx, H, W),
                 gather_window(image.to(dt), idx, self.cfg.patch),
                 (y_pts / 10).to(dt), y_pts.sigmoid().to(dt)]
        feats = torch.cat([q for q in parts if q is not None], dim=-1)
        delta = self.out(self.mlp(feats))[..., 0]                                # [B, n]
        flat = logits.reshape(B, 1, H * W)
        flat = flat.scatter_add(2, idx[:, None], delta[:, None].to(flat.dtype))
        return flat.reshape(B, 1, H, W)
