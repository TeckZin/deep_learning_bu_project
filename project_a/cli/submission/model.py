"""Recurrent token refiner for EC523 Project A (road segmentation).

Everything the refiner needs is inside submission/ (shipped as one package):
    config.py        architecture presets (ACTIVE = the one build_refiner() uses by default)
    tokenizers.py    (f, y_t) -> one fused token per patch            doc stages 5, 7, 8
    memory.py        grid -> z_0 (memory initialization)              doc stage 6
    core.py          the ONE shared transformer, model.core           doc stages 9-11
    output_heads.py  grid tokens -> full-resolution correction dy     doc stages 12-13
    pos.py           2D position codes (additive sinusoidal, RoPE)
    image.py         the image packed into f, and the image CNN used inside the loop
    point_head.py    K7: a budget of the most uncertain pixels re-read with richer features (point.use)

Two refiner classes, picked by memory.kind:
    "slots"    Refiner          z = memory tokens next to the grid in the core (attempt6, attempt7)
    "spatial"  SpatialRefiner   z = maps parallel to y, image inside the loop  (attempt10)

    state = model.initialize(features, y_0)                # z_0 = I(f, y_0)
    repeat K times (the caller owns the loop, the model never sees K):
        state, y = model.step(features, state, y)          # (z_t+1, y_t+1) = R(f, z_t, y_t)

One step:
    grid  = Tokenize(f, y_t)
    [grid', z_t+1] = core([grid, z_t])                     # ONE core call
    y_t+1 = y_t + Head(grid', y_t)                         # a correction, not a new mask

Rules required by predict.py / the tests:
  * build_refiner(feature_channels) returns the model; every layer is created in __init__.
  * model.core is one nn.Module, called exactly once per step(); initialize() never calls it.
  * pos_offset is a plain attribute (not a parameter or buffer, not in the checkpoint).
    train.py sets it to the crop position; inference never touches it (None = full tile).
"""
from dataclasses import replace

import torch
from torch import nn

from torch.nn import functional as F

from .config import config_from_metadata, get_config
from .core import Core
from .image import build_image_cnn, packed_channels, unpack_image
from .maps import N_MAPS, error_maps
from .memory import MEMORIES, SpatialMemory
from .output_heads import HEADS, SpatialHead
from .point_head import PointHead
from .pos import rope2d
from .tokenizers import TOKENIZERS, SplitTokenizer


class Refiner(nn.Module):
    def __init__(self, c_in, cfg) -> None:
        super().__init__()
        if cfg.image.use or cfg.core.pos != "add" or cfg.point.use or cfg.memory.carry_tokens or cfg.memory.commit:
            raise ValueError("The slots refiner supports neither image.use, RoPE, point.use nor memory.carry_tokens; "
                             "use memory.kind=spatial")
        self.cfg = cfg
        self.patch = cfg.patch
        c = cfg.core
        # Attribute names (tok, init, core, head) are the checkpoint key prefixes: keep them.
        self.tok = TOKENIZERS[cfg.tokenizer.kind](c_in, cfg.d, cfg.patch, cfg.tokenizer)
        self.init = MEMORIES[cfg.memory.kind](cfg.d, c.heads, cfg.memory)
        self.core = Core(cfg.d, c.heads, c.layers, dim_ff=c.ff_mult * cfg.d, dropout=c.dropout,
                         mode=c.mode, n_mem=cfg.memory.nz)
        self.head = HEADS[cfg.head.kind](cfg.d, cfg.patch, cfg.head)
        self.pos_offset = None

    def initialize(self, features, initial_logits):
        """z_0 = I(f, y_0). Called once before step 1; does not call the core."""
        grid, _, _ = self.tok(features, initial_logits, self.pos_offset)
        return self.init(grid)                                       # [B, nz, d]

    def step(self, features, state, previous_logits):
        """One refinement step: (z_t, y_t) -> (z_t+1, y_t+1)."""
        grid, h, w = self.tok(features, previous_logits, self.pos_offset)   # [B, N, d]
        n, nz = grid.shape[1], state.shape[1]
        out = self.core(torch.cat([grid, state], dim=1))                    # ONE core call
        grid_out, next_state = out.split([n, nz], dim=1)
        dy = self.head(grid_out, h, w, previous_logits)                     # [B, 1, H, W]
        return next_state, previous_logits + dy


class SpatialRefiner(nn.Module):
    """attempt10: encoder core over fused (x, y, z) tokens, the image inside the loop, z as maps.

        z_0 = Memory(x, y_0)                                  # [B, Cz, H/s, W/s]
        one step:
            x, image  = unpack(f)                             # image packed into f (image.py)
            E         = ImageCNN(image[, y_t, z_t])           # full-res edge features (image.cond; image.trunk=unet: U-Net)
            tokens    = Tokenize(x, E, y_t, z_t)              # one fused token per patch
            tokens    = core(tokens, rope)                    # ONE core call
            dy, z_t+1 = Head(tokens, y_t, z_t, E)
            y_t+1     = y_t + dy
            y_t+1     = PointHead(y_t+1, tokens, x, E, image, z_t+1)   # point.use only (K7)

    memory.carry_tokens (attempt12): state = (z, h), h [B, d, h/p, w/p] = the previous step's core output.
            tokens    = Tokenize(x, E, y_t, z_t) + Linear(LN(h_t))   # zero-initialized: starts as attempt11
            h_t+1     = core output tokens                          # h_0 = 0; bounded by the core's final norm

    memory.commit (attempt13, C1 + C2): state = (z, h or None, c), c [B, 1, H, W] in {0, 1}, c_0 = 0.
            tokens, dy see c as an extra input channel (memory.commit_input)
            y_t+1     = y_t where c_t, else y_t + dy                  # committed pixels never change again
            c_t+1     = c_t | (|y_t+1| > commit_tau)                  # from the detached y: no gradient through c

    c_in counts every channel of f, packed image included (base.feature_channels).
    """

    def __init__(self, c_in, cfg) -> None:
        super().__init__()
        if cfg.tokenizer.kind != "split" or cfg.head.kind != "spatial":
            raise ValueError("memory.kind=spatial needs tokenizer.kind=split and head.kind=spatial")
        c_x = c_in - packed_channels(cfg)
        if c_x <= 0:
            raise ValueError(f"{c_in} feature channels, but image.use packs {packed_channels(cfg)} image "
                             "channels into f: wrap the base in submission.image.ImagePackedBase")
        self.cfg = cfg
        self.patch = cfg.patch
        c, m = cfg.core, cfg.memory
        c_edges = cfg.image.hidden if cfg.image.use else 0
        if cfg.image.use and not (cfg.image.to_tokens or cfg.image.to_head):
            raise ValueError("image.to_tokens and image.to_head both off leave the image CNN unused: set image.use=false")
        if cfg.point.use and not cfg.image.to_head:
            raise ValueError("point.use reads E: keep image.to_head on")
        self.edges_to_tokens = cfg.image.use and cfg.image.to_tokens
        self.edges_to_head = cfg.image.use and cfg.image.to_head
        # Attribute names are the checkpoint key prefixes: keep them.
        self.image = build_image_cnn(cfg.image, m.channels) if cfg.image.use else None
        self.commit = m.commit
        c_commit = 1 if (m.commit and m.commit_input) else 0
        self.maps = cfg.maps.use                                         # R3: fixed error maps of y_t as inputs
        c_aux = c_commit + (N_MAPS if self.maps else 0)                  # extra full-res answer channels
        self.tok = SplitTokenizer(c_x, c_edges if self.edges_to_tokens else 0, m.channels, m.stride, cfg.d, cfg.patch, cfg.tokenizer,
                                  add_pos=c.pos in ("add", "both"), c_commit=c_aux)
        self.init = SpatialMemory(c_x, m)
        self.core = Core(cfg.d, c.heads, c.layers, dim_ff=c.ff_mult * cfg.d, dropout=c.dropout,
                         mode=c.mode, pos=c.pos)
        self.head = SpatialHead(cfg.d, cfg.patch, cfg.head, c_edges if self.edges_to_head else 0, m.channels,
                                c_commit=c_aux)
        if self.maps:                     # map channels are the last inputs: zero weights, so it starts as the base
            with torch.no_grad():
                self.tok.tok_y.weight[:, -N_MAPS:].zero_()
                self.head.stack[0].weight[:, -N_MAPS:].zero_()
        if cfg.point.use and not cfg.image.use:
            raise ValueError("point.use needs image.use (the point head reads the image)")
        self.points = PointHead(cfg.d, c_x, c_edges, m.channels, cfg.point) if cfg.point.use else None
        self.carry = None
        if m.carry_tokens:                 # attempt12: last step's core output -> this step's input tokens
            self.carry = nn.Sequential(nn.LayerNorm(cfg.d), nn.Linear(cfg.d, cfg.d))
            nn.init.zeros_(self.carry[1].weight)                     # adds 0 at init: every step = attempt11
            nn.init.zeros_(self.carry[1].bias)
        self.pos_offset = None

    def split_features(self, features):
        """Packed f -> (frozen features x, normalized image or None)."""
        if self.image is None:
            return features, None
        return unpack_image(features, self.cfg.image.stride)

    def initialize(self, features, initial_logits):
        """z_0 = Memory(x, y_0) (h_0 = 0 with memory.carry_tokens, c_0 = 0 with memory.commit). Called once before
        step 1; no core call."""
        x, _ = self.split_features(features)
        z = self.init(x, initial_logits)
        h = None
        if self.carry is not None:
            H, W = initial_logits.shape[-2:]
            h = z.new_zeros(z.shape[0], self.cfg.d, H // self.patch, W // self.patch)
        if self.commit:
            return z, h, torch.zeros_like(initial_logits, dtype=torch.float32)
        return z if h is None else (z, h)

    def step(self, features, state, previous_logits):
        """One refinement step: (z_t, y_t) -> (z_t+1, y_t+1)."""
        x, image = self.split_features(features)
        z, carried = state_parts(state)
        committed = commit_mask(state)                                   # attempt13: c_t, or None
        c_in = committed if (committed is not None and self.cfg.memory.commit_input) else None
        if self.maps:                                                    # R3: error maps of y_t (no gradient)
            mp = self.cfg.maps
            maps = error_maps(previous_logits, mp.iters, mp.endpoint_radius, mp.gap_radius)
            c_in = maps if c_in is None else torch.cat([c_in.float(), maps], dim=1)
        edges = None
        if image is not None:
            if image.shape[-2:] != previous_logits.shape[-2:]:          # image not a multiple of 16
                image = F.interpolate(image, size=previous_logits.shape[-2:], mode="bilinear",
                                      align_corners=False)
            edges = self.image(image, previous_logits, z)                # CNN inside the loop
        tokens, h, w = self.tok(x, edges if self.edges_to_tokens else None, previous_logits, z, self.pos_offset,
                                commit=c_in)
        if carried is not None:                                          # attempt12: last step's reasoning
            tokens = tokens + self.carry(carried.flatten(2).transpose(1, 2).to(tokens.dtype))
        rope = None
        if self.core.rope:
            rope = rope2d(h, w, self.cfg.d // self.cfg.core.heads, tokens.device, self.pos_offset)
        tokens = self.core(tokens, rope)                                 # ONE core call
        dy, next_z = self.head(tokens, h, w, previous_logits, z, edges if self.edges_to_head else None, commit=c_in)
        y = previous_logits + dy
        if self.points is not None:
            y = self.points(y, tokens, h, w, x, edges, image, next_z)
        next_h = None
        if self.carry is not None:
            # float32 even under autocast: h is carried across K steps, like z and y
            next_h = tokens.transpose(1, 2).reshape(tokens.shape[0], -1, h, w).float()
        if committed is not None:
            y = torch.where(committed > 0.5, previous_logits.to(y.dtype), y)          # committed: unchanged
            confident = (y.detach().abs() > self.cfg.memory.commit_tau).float()
            return (next_z, next_h, torch.maximum(committed, confident)), y
        return (next_z if next_h is None else (next_z, next_h)), y


def state_parts(state):
    """Recurrent state -> (z, h): h is the carried core output with memory.carry_tokens (attempt12), else None.

    State layouts: z | (z, h) with memory.carry_tokens | (z, h or None, c) with memory.commit (attempt13)."""
    return (state[0], state[1]) if isinstance(state, tuple) else (state, None)


def commit_mask(state):
    """The commit map c of a memory.commit state (attempt13), else None."""
    return state[2] if isinstance(state, tuple) and len(state) == 3 else None


def detach_state(state):
    """Detach every tensor of the recurrent state (see state_parts for the layouts)."""
    if isinstance(state, tuple):
        return tuple(None if s is None else s.detach() for s in state)
    return state.detach()


def build_refiner(feature_channels, cfg=None):
    """Entry point used by predict.py, infer.py, train.py and make_demo.py.

    cfg=None -> the ACTIVE preset in submission/config.py (the staff runner passes nothing).
    The staff runner's base returns only its encoder features, never the packed image, so with
    cfg=None the image CNN is turned off (image.use=False). Code that packs the image (train.py,
    infer.py, examples.py) always passes the config explicitly.
    """
    if cfg is None:
        cfg = get_config()
        if cfg.image.use:
            cfg = replace(cfg, image=replace(cfg.image, use=False))
    model_class = SpatialRefiner if cfg.memory.kind == "spatial" else Refiner
    return model_class(c_in=feature_channels, cfg=cfg)


def load_refiner(path, feature_channels, device="cpu", prefix=""):
    """Build the refiner a checkpoint was trained with (config from its metadata) and load it.

    prefix: key prefix inside a bundled file (infer.py's submission weights use "refiner.").
    Checkpoints without stored config fall back to the ACTIVE preset.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), framework="pt") as fh:
        meta = fh.metadata() or {}
    model = build_refiner(feature_channels, config_from_metadata(meta))
    state = load_file(str(path), device=str(device))
    if prefix:
        state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    model.load_state_dict(state, strict=True)
    return model.to(device)


if __name__ == "__main__":
    # From the cli folder:  python -m submission.model
    from .config import PRESETS

    for name, cfg in PRESETS.items():
        extra = packed_channels(cfg)                       # image channels packed into f, if any
        model = build_refiner(5 + extra, cfg).eval()
        f = torch.randn(2, 5 + extra, 4, 5)
        y0 = torch.randn(2, 1, 64, 80)
        with torch.no_grad():
            z, y, ys = model.initialize(f, y0), y0, []
            for _ in range(4):
                z, y = model.step(f, z, y)
                ys.append(y)
            z2, y2 = model.initialize(f, y0), y0
            for _ in range(2):
                z2, y2 = model.step(f, z2, y2)
        big = build_refiner(384 + extra, cfg)
        print(f"{name:10s} y4 {tuple(ys[-1].shape)}  prefix K2==K4 {torch.allclose(y2, ys[1], atol=1e-6)}"
              f"  changes y {not torch.equal(ys[0], y0)}"
              f"  params@384 {sum(p.numel() for p in big.parameters()):,}"
              f" (core {sum(p.numel() for p in big.core.parameters()):,})")
