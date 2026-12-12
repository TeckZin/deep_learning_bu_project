"""Refiner architecture config: one dataclass per module, named presets, and overrides.

Every architecture we train is a preset here. Changing a field changes the model
(and usually the checkpoint layout), so add a NEW preset instead of editing one that
has trained weights.

    build_refiner(c)                     -> PRESETS[ACTIVE]   (what predict.py / infer.py use)
    build_refiner(c, get_config("attempt6"))
    apply_overrides(cfg, ["core.layers=6", "tokenizer.fuse=concat"])   (ablations)

train.py stores the resolved config in the checkpoint metadata, so a checkpoint can
always be rebuilt with config_from_metadata(), whatever ACTIVE says.
"""
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
import json


@dataclass(frozen=True)
class TokenizerConfig:
    """Doc stages 5, 7, 8: patchify features f and answer y_t (and memory z_t), fuse into one token per patch."""
    kind: str = "fused"           # "fused" (f, y) | "split" (x, y, z each tokenized, then fused; attempt10)
    fuse: str = "sum"             # fused: "sum" | "concat";  split: "concat" | "mlp"
    feat_norm: bool = True        # fused only: LayerNorm over the frozen feature channels first (attempt7)
    uncertainty: bool = True      # fused only: add a 4p(1-p) channel to the answer patches (attempt7)


@dataclass(frozen=True)
class MemoryConfig:
    """Doc stage 6: how z_0 is made and what is carried between steps."""
    kind: str = "slots"           # "slots": nz learned tokens | "spatial": Cz maps at H/stride (attempt10)
    nz: int = 32                  # slots only
    channels: int = 16            # spatial only: Cz
    stride: int = 4               # spatial only: z is [B, Cz, H/stride, W/stride]
    # spatial only (attempt12, docs/experiments/DatedDevelopmentPlans/loop_architecture_review.md "A1"): also carry the core's output
    # tokens h between steps, so state = (z, h). Each step adds Linear(LN(h_t)) (zero-initialized) to its input
    # tokens, and h_t+1 = the core output. h_0 = 0. Off = attempt10/11 behaviour (old checkpoints load as off).
    carry_tokens: bool = False
    # spatial only (attempt13, docs/experiments/DatedDevelopmentPlans/confidence_ordered_refinement.md "C1", "C2"): commit confident
    # pixels, as masked-diffusion LMs commit confident tokens. state gains c (0/1 map at full resolution, c_0 = 0,
    # so step 1 may change any pixel). After each step c_t = c_t-1 | (|y_t| > commit_tau), and a committed pixel
    # keeps its logit in every later step (training and inference; c comes from the detached y, no gradient).
    # commit_input (C2): c is also an input channel of tok_y and of the dense head. Off = attempt11/12 behaviour
    # (old checkpoints load as off). commit_tau changes no weights: it can be changed on a trained checkpoint.
    commit: bool = False
    commit_tau: float = 3.0
    commit_input: bool = True


@dataclass(frozen=True)
class CoreConfig:
    """Doc stages 9-11: the ONE shared transformer (QKV, attention, FFN, norms, layers)."""
    mode: str = "self"            # "self" (all tokens attend) | "cross" (grid <-> memory only)
    pos: str = "add"              # "add" (sinusoidal on tokens) | "rope" (2D RoPE on Q, K) | "both"
    layers: int = 4
    heads: int = 8
    ff_mult: int = 4
    dropout: float = 0.05


@dataclass(frozen=True)
class HeadConfig:
    """Doc stages 12-13: grid tokens -> full-resolution correction dy (and z_t+1 for spatial memory)."""
    kind: str = "pixelshuffle"    # "pixelshuffle" | "spatial" (also sees the image, writes z; attempt10)
    hidden: int = 64
    dilations: tuple = (1, 2, 4, 8, 1)
    ctx: int = 16                 # core-output channels fed to the full-res conv stack (0 = off)
    gate: bool = True             # dy = (coarse + r) * sigmoid(g + 2)  (attempt7)
    # How tokens become the coarse full-res map (docs/experiments/attempt10_patch_seams.md):
    #   "shuffle"  each token writes its own patch x patch block (pixel_shuffle); seams on the patch grid
    #   "bilinear" each token writes a coarse_sub x coarse_sub grid, upsampled bilinearly (fix C)
    #   "overlap"  each token writes a 2*patch block, tent-weighted and summed with neighbours (fix D)
    coarse: str = "shuffle"
    coarse_sub: int = 4           # bilinear only: values per token side (1 = one value per token)
    # Cap on each step's logit update (track K1, docs/experiments/DatedDevelopmentPlans/next_steps_loss_and_iteration.md):
    # dy = dy_cap * tanh(dy / dy_cap), so one step can move a logit by at most dy_cap and later steps
    # must continue the work. 0 = off (unchanged behaviour; checkpoints without the field load as 0).
    dy_cap: float = 0.0


@dataclass(frozen=True)
class ImageConfig:
    """The full-resolution image inside the loop (TA ruling 2026-11-18), packed into f (submission/image.py)."""
    use: bool = False
    stride: int = 16              # packing stride = the feature grid stride (H/16)
    hidden: int = 24              # channels of the full-resolution image CNN
    layers: int = 3
    # What the CNN knows about the loop state (docs/experiments/DatedDevelopmentPlans/image_cnn_focus.md). Old checkpoints load as "none".
    #   none:   image only, so E is the same at every step (attempt10/11)
    #   concat: option 1, [image, p_t, 4p_t(1-p_t), up(z_t)] as the CNN input
    #   spade:  option 2, per-pixel scale/shift after each conv from a small conv net on
    #           [p_t, 4p_t(1-p_t), up(z_t)] (SPADE, Park et al. 2019); zero-initialized, so it starts as "none"
    cond: str = "none"
    cond_hidden: int = 16         # spade: channels of the shared conditioning trunk
    # Which CNN (B1, docs/experiments/DatedDevelopmentPlans/loop_architecture_review.md). Old checkpoints load as "flat".
    #   flat: `layers` 3x3 convs at full resolution (attempt10/11/12), receptive field ~7 px
    #   unet: image-only U-Net, levels at strides 1, 2, 4, 8 with trunk_channels, GroupNorm, skips; receptive field
    #         ~100 px for missing / false road pieces. Output is still `hidden` channels at full resolution.
    #         cond=none or spade (the loop state modulates the bottleneck and the decoder levels).
    trunk: str = "flat"
    trunk_channels: tuple = (32, 64, 96, 128)
    # Where E goes (ablations, docs/experiments/DatedDevelopmentPlans/image_cnn_focus.md). Old checkpoints load as both on.
    to_tokens: bool = True        # E avg-pooled per patch into tok_x (the core sees the image)
    to_head: bool = True          # E at full resolution into the dense head


@dataclass(frozen=True)
class PointConfig:
    """K7 point head (submission/point_head.py, docs/experiments/DatedDevelopmentPlans/loop_improvement_plan.md): after the dense
    update, each step re-reads a budget of its most uncertain pixels with richer per-point features.
    Spatial refiner with image.use only. Off by default (checkpoints without the field load as off)."""
    use: bool = False
    budget: float = 0.02          # share of the pixels refined per step
    hidden: int = 128
    layers: int = 3               # MLP layers (the last is zero-initialized: identity at init)
    patch: int = 5                # raw RGB window per point (odd)
    oversample: int = 3           # training: oversample * n random candidates ...
    beta: float = 0.75            # ... of which beta * n most uncertain are kept; the rest of the budget uniform


@dataclass(frozen=True)
class MapsConfig:
    """R3 (submission/maps.py, docs/experiments/DatedDevelopmentPlans/next_round_plan.md §3): fixed error maps of y_t (skeleton, endpoints,
    gaps) as extra input channels of tok_y and the dense head. Spatial refiner only. Old checkpoints load as off."""
    use: bool = False
    iters: int = 15               # skeleton erosions (roads up to ~2 * iters px wide reduce to a line)
    endpoint_radius: int = 4      # endpoints widened to a (2r+1) square so the 16-px patch embedding sees them
    gap_radius: int = 4           # closing radius: gaps up to ~2r px across count as break candidates


@dataclass(frozen=True)
class RefinerConfig:
    d: int = 256
    patch: int = 16
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    core: CoreConfig = field(default_factory=CoreConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    image: ImageConfig = field(default_factory=ImageConfig)
    point: PointConfig = field(default_factory=PointConfig)
    maps: MapsConfig = field(default_factory=MapsConfig)


PRESETS = {
    # attempt7 (git tag attempt7): the defaults above.
    "attempt7": RefinerConfig(),
    # attempt6: attempt7 without its tokenizer and head changes.
    "attempt6": RefinerConfig(
        tokenizer=TokenizerConfig(feat_norm=False, uncertainty=False),
        head=HeadConfig(ctx=0, gate=False)),
    # attempt10 (docs/experiments/attempt10_design.md): 6-layer encoder core with 2D RoPE over fused
    # (x, y, z) tokens, the image in a CNN inside the loop, and z as 16 maps at H/4.
    "attempt10": RefinerConfig(
        tokenizer=TokenizerConfig(kind="split", fuse="concat"),
        memory=MemoryConfig(kind="spatial", channels=16, stride=4),
        core=CoreConfig(pos="rope", layers=6, heads=8, ff_mult=4),
        head=HeadConfig(kind="spatial"),
        image=ImageConfig(use=True)),
    # attempt11 (docs/historical/attempt11_design.md): attempt10 with 4 core layers (as good as 6 on
    # fold 0) and a seam-free coarse map (each token writes a 4x4 grid, upsampled bilinearly).
    "attempt11": RefinerConfig(
        tokenizer=TokenizerConfig(kind="split", fuse="concat"),
        memory=MemoryConfig(kind="spatial", channels=16, stride=4),
        core=CoreConfig(pos="rope", layers=4, heads=8, ff_mult=4),
        head=HeadConfig(kind="spatial", coarse="bilinear", coarse_sub=4),
        image=ImageConfig(use=True)),
    # attempt12 (docs/experiments/DatedDevelopmentPlans/loop_architecture_review.md "A1"): attempt11 that also carries the core's
    # output tokens between steps (state = (z, h)), as RAFT, TRM and looped transformers carry their hidden state.
    "attempt12": RefinerConfig(
        tokenizer=TokenizerConfig(kind="split", fuse="concat"),
        memory=MemoryConfig(kind="spatial", channels=16, stride=4, carry_tokens=True),
        core=CoreConfig(pos="rope", layers=4, heads=8, ff_mult=4),
        head=HeadConfig(kind="spatial", coarse="bilinear", coarse_sub=4),
        image=ImageConfig(use=True)),
    # attempt13 (docs/experiments/DatedDevelopmentPlans/confidence_ordered_refinement.md, C1 + C2): attempt11 that commits pixels with
    # |logit| > 3 after each step (they never change again) and shows the commit map to tok_y and the head.
    "attempt13": RefinerConfig(
        tokenizer=TokenizerConfig(kind="split", fuse="concat"),
        memory=MemoryConfig(kind="spatial", channels=16, stride=4, commit=True, commit_tau=3.0, commit_input=True),
        core=CoreConfig(pos="rope", layers=4, heads=8, ff_mult=4),
        head=HeadConfig(kind="spatial", coarse="bilinear", coarse_sub=4),
        image=ImageConfig(use=True)),
}

# The preset build_refiner() uses when no config is given (staff predict.py, and
# infer.py for checkpoints without stored config), and train.py's default --arch.
# With no config, build_refiner() turns image.use off: the staff runner's base never packs the
# image into f. Our submission (infer.py) always passes the checkpoint's stored config.
# Final model C (LITL Refiner) = attempt11 + --set image.trunk=unet image.trunk_channels=16,32,48,64
# image.cond=spade (stored in its checkpoint); see the root README, "Reproduce C".
ACTIVE = "attempt11"


def get_config(name=None):
    name = name or ACTIVE
    if name not in PRESETS:
        raise KeyError(f"Unknown preset {name!r}; choose from {sorted(PRESETS)}")
    return PRESETS[name]


def _parse_value(text, current):
    if isinstance(current, bool):
        if text.lower() not in ("true", "false", "1", "0"):
            raise ValueError(f"Expected true/false, got {text!r}")
        return text.lower() in ("true", "1")
    if isinstance(current, tuple):
        return tuple(int(x) for x in text.strip("()[]").split(",") if x.strip())
    return type(current)(text)


def apply_overrides(cfg, overrides):
    """overrides: iterable of "section.field=value" (e.g. core.layers=6) or "field=value" (e.g. d=192)."""
    for item in overrides or ():
        key, sep, text = item.partition("=")
        path = key.strip().split(".")
        if not sep or len(path) > 2:
            raise ValueError(f"Override must look like section.field=value, got {item!r}")
        if len(path) == 1:
            if not hasattr(cfg, path[0]) or is_dataclass(getattr(cfg, path[0])):
                raise KeyError(f"Unknown config field {key!r}")
            cfg = replace(cfg, **{path[0]: _parse_value(text.strip(), getattr(cfg, path[0]))})
        else:
            section = getattr(cfg, path[0], None)
            if not is_dataclass(section) or path[1] not in {f.name for f in fields(section)}:
                raise KeyError(f"Unknown config field {key!r}")
            value = _parse_value(text.strip(), getattr(section, path[1]))
            cfg = replace(cfg, **{path[0]: replace(section, **{path[1]: value})})
    return cfg


def config_to_json(cfg):
    return json.dumps(asdict(cfg), sort_keys=True)


def config_from_json(text):
    raw = json.loads(text)
    sections = {"tokenizer": TokenizerConfig, "memory": MemoryConfig, "core": CoreConfig,
                "head": HeadConfig, "image": ImageConfig, "point": PointConfig, "maps": MapsConfig}
    kwargs = {}
    for key, value in raw.items():
        if key in sections:
            value = sections[key](**{k: tuple(v) if isinstance(v, list) else v
                                     for k, v in value.items()})
        kwargs[key] = value
    return RefinerConfig(**kwargs)


def config_from_metadata(metadata):
    """Config stored by train.py in a checkpoint's metadata, or None for older checkpoints."""
    text = (metadata or {}).get("refiner_cfg")
    return config_from_json(text) if text else None
