"""Output heads (doc stages 12 CNN, 13 head): grid tokens -> full-resolution correction dy.

The current head sees only the core's output and the current answer (state-conditioned detail
recovery, which the handout allows). Because heads run inside the loop (in every step()), they may
also take the image or features as input (TA, 2026-11-18); using the image on the final prediction
after the loop is not allowed. See docs/ChangingTheArchitecture.md.
"""
import torch
from torch import nn
from torch.nn import functional as F

COARSE_MODES = ("shuffle", "bilinear", "overlap")


def coarse_size(patch, mode, sub):
    """Values each token writes for the coarse map (the output size of the head's proj)."""
    if mode == "shuffle":
        return patch * patch
    if mode == "bilinear":
        if sub < 1 or patch % sub:
            raise ValueError(f"head.coarse_sub must divide the patch size {patch}, got {sub}")
        return sub * sub
    if mode == "overlap":
        if patch % 2:
            raise ValueError(f"head.coarse='overlap' needs an even patch size, got {patch}")
        return 4 * patch * patch
    raise ValueError(f"head.coarse must be one of {COARSE_MODES}, got {mode!r}")


def tent_window(patch, device=None, dtype=None):
    """1D tent over a 2*patch block, sampled at pixel centres. Blocks placed every `patch` px sum to 1."""
    k = torch.arange(2 * patch, device=device, dtype=dtype if dtype is not None else torch.float32)
    return torch.where(k < patch, (k + 0.5) / patch, (2 * patch - k - 0.5) / patch)


def coarse_map(values, h, w, patch, mode, sub):
    """Token outputs [B, h*w, coarse_size] -> coarse map [B, 1, h*patch, w*patch].

    shuffle:  pixel_shuffle; each block depends on one token, so neighbouring blocks can step at
              their shared edge (the patch-grid seams).
    bilinear: a sub x sub grid per token, upsampled bilinearly over the whole map: continuous across
              token borders; the full-res CNN draws the detail.
    overlap:  each token writes a 2*patch block centred on its patch, weighted by a fixed separable tent
              and summed with F.fold (every pixel blends the 2x2 nearest tokens). Divided by the summed
              weights, so a constant prediction stays exactly constant, also at the tile border.
    """
    B, _, n = values.shape
    x = values.transpose(1, 2)                                            # [B, n, h*w]
    if mode == "shuffle":
        return F.pixel_shuffle(x.reshape(B, n, h, w), patch)
    if mode == "bilinear":
        grid = F.pixel_shuffle(x.reshape(B, n, h, w), sub) if sub > 1 else x.reshape(B, 1, h, w)
        return F.interpolate(grid, size=(h * patch, w * patch), mode="bilinear", align_corners=False)
    if mode == "overlap":
        t = tent_window(patch, values.device, values.dtype)
        window = torch.outer(t, t).reshape(1, -1, 1)                       # row-major, as F.fold expects
        fold = dict(output_size=(h * patch, w * patch), kernel_size=2 * patch, stride=patch,
                    padding=patch // 2)
        out = F.fold(x * window, **fold)
        norm = F.fold(window.expand(1, -1, h * w), **fold)
        return out / norm
    raise ValueError(f"head.coarse must be one of {COARSE_MODES}, got {mode!r}")


def cap_update(dy, cap):
    """head.dy_cap: squash dy smoothly into (-cap, cap) with cap * tanh(dy / cap); identity when cap <= 0.
    Near 0 it is the identity (slope 1), so small corrections pass unchanged; only large ones are limited."""
    if cap <= 0:
        return dy
    return cap * torch.tanh(dy / cap)


class PixelShuffleHead(nn.Module):
    """grid tokens [B, h*w, d] -> dy [B, 1, H, W].

    1. Tokens -> a coarse full-res map of logits (coarse dy). head.coarse picks how: one
       patch x patch block per token (pixel_shuffle, default), bilinear, or overlapping blocks.
    2. A dilated conv stack on [coarse dy, current probability, ctx channels] sharpens
       edges and thin roads at full resolution. Dilations (1, 2, 4, 8, 1) give each
       output pixel ~31 px of context.
    ctx > 0: a few channels of the core's output tokens, upsampled, so the stack knows
             WHAT the core decided around each pixel, not only the 1-channel dy.
    gate:    two outputs r, g and dy = (coarse + r) * sigmoid(g + 2), so a step can leave
             already-correct pixels alone. Without it: dy = coarse + r.
    """

    def __init__(self, d, patch, cfg) -> None:
        super().__init__()
        self.patch = patch
        self.gate = cfg.gate
        self.dy_cap = cfg.dy_cap
        self.coarse, self.coarse_sub = cfg.coarse, cfg.coarse_sub
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, coarse_size(patch, cfg.coarse, cfg.coarse_sub))
        # Small, not zero: the untrained refiner stays near y_0 but every step still
        # changes the mask (the staff tests check that updates change the prediction).
        nn.init.normal_(self.proj.weight, std=0.01)
        nn.init.zeros_(self.proj.bias)
        self.ctx = nn.Linear(d, cfg.ctx) if cfg.ctx > 0 else None
        layers, c = [], 2 + cfg.ctx
        for dil in cfg.dilations:
            layers += [nn.Conv2d(c, cfg.hidden, 3, padding=dil, dilation=dil), nn.GELU()]
            c = cfg.hidden
        layers.append(nn.Conv2d(c, 2 if cfg.gate else 1, 3, padding=1))
        self.refine = nn.Sequential(*layers)
        # Last conv starts at zero: r = 0 (and gate = sigmoid(2) ~ 0.88) at initialization.
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, tokens, h, w, logits):
        H, W = logits.shape[-2:]
        B = tokens.shape[0]
        t = self.norm(tokens)
        dy = coarse_map(self.proj(t), h, w, self.patch, self.coarse, self.coarse_sub)   # [B, 1, h*p, w*p]
        if tuple(dy.shape[-2:]) != (H, W):
            dy = F.interpolate(dy, size=(H, W), mode="bilinear", align_corners=False)
        inputs = [dy, logits.sigmoid().to(dy.dtype)]
        if self.ctx is not None:
            c = self.ctx(t).transpose(1, 2).reshape(B, -1, h, w)             # [B, ctx, h, w]
            c = F.interpolate(c, size=(H, W), mode="bilinear", align_corners=False)
            inputs.append(c.to(dy.dtype))
        out = self.refine(torch.cat(inputs, dim=1))
        if not self.gate:
            return cap_update(dy + out, self.dy_cap)
        r, g = out[:, :1], out[:, 1:]
        return cap_update((dy + r) * torch.sigmoid(g + 2.0), self.dy_cap)


class SpatialHead(nn.Module):
    """(core tokens, y_t, z_t, image edges E) -> (dy, z_t+1) (attempt10).

    1. Tokens -> a coarse full-res map of logits (coarse dy; how depends on head.coarse, see
       coarse_map), plus ctx channels of the core output, as in PixelShuffleHead.
    2. A dilated conv stack at full resolution on [coarse dy, p, ctx, E, up(z)]: E lets it put the
       road boundary on the actual pixels; z brings what earlier steps noted.
    3. Two outputs from the stack's features:
         dy   = (coarse + r) * sigmoid(g + 2)         gated correction (as attempt7's gate)
         z'   = (1 - u) * z + u * tanh(c)             GRU-style update at z's resolution; bounded for any K
    """

    def __init__(self, d, patch, cfg, c_edges, cz, c_commit=0) -> None:
        super().__init__()
        self.patch = patch
        self.dy_cap = cfg.dy_cap
        self.coarse, self.coarse_sub = cfg.coarse, cfg.coarse_sub
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, coarse_size(patch, cfg.coarse, cfg.coarse_sub))
        # Small, not zero: the untrained refiner stays near y_0 but every step still changes the mask.
        nn.init.normal_(self.proj.weight, std=0.01)
        nn.init.zeros_(self.proj.bias)
        self.ctx = nn.Linear(d, cfg.ctx) if cfg.ctx > 0 else None
        layers, c = [], 2 + cfg.ctx + c_edges + cz + c_commit                 # + commit map c (attempt13)
        for dil in cfg.dilations:
            layers += [nn.Conv2d(c, cfg.hidden, 3, padding=dil, dilation=dil), nn.GELU()]
            c = cfg.hidden
        self.stack = nn.Sequential(*layers)
        self.dy_out = nn.Conv2d(cfg.hidden, 2, 3, padding=1)                   # r, g
        nn.init.zeros_(self.dy_out.weight)                                     # r = 0, gate ~ 0.88 at init
        nn.init.zeros_(self.dy_out.bias)
        self.z_out = nn.Conv2d(cfg.hidden + cz, 2 * cz, 3, padding=1)          # u, c
        self.gate_mean = None          # mean u of the last call, read by evaluation.loop_diagnostics

    def forward(self, tokens, h, w, logits, z, edges=None, commit=None):
        H, W = logits.shape[-2:]
        B = tokens.shape[0]
        t = self.norm(tokens)
        coarse = coarse_map(self.proj(t), h, w, self.patch, self.coarse, self.coarse_sub)   # [B, 1, h*p, w*p]
        if tuple(coarse.shape[-2:]) != (H, W):
            coarse = F.interpolate(coarse, size=(H, W), mode="bilinear", align_corners=False)
        inputs = [coarse, logits.sigmoid().to(coarse.dtype)]
        if self.ctx is not None:
            c = self.ctx(t).transpose(1, 2).reshape(B, -1, h, w)
            inputs.append(F.interpolate(c, size=(H, W), mode="bilinear", align_corners=False).to(coarse.dtype))
        if edges is not None:
            inputs.append(edges.to(coarse.dtype))
        inputs.append(F.interpolate(z, size=(H, W), mode="bilinear", align_corners=False).to(coarse.dtype))
        if commit is not None:
            inputs.append(commit.to(coarse.dtype))
        feats = self.stack(torch.cat(inputs, dim=1))                         # [B, hidden, H, W]

        r, g = self.dy_out(feats).chunk(2, dim=1)
        dy = cap_update((coarse + r) * torch.sigmoid(g + 2.0), self.dy_cap)

        pooled = F.adaptive_avg_pool2d(feats, z.shape[-2:])                  # to z's resolution
        u, c = self.z_out(torch.cat([pooled, z.to(pooled.dtype)], dim=1)).chunk(2, dim=1)
        u = torch.sigmoid(u)
        self.gate_mean = u.detach().float().mean()
        return dy, (1 - u) * z + u * torch.tanh(c)


HEADS = {"pixelshuffle": PixelShuffleHead}
