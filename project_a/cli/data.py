"""Data (doc stage 1): tile loading, training augmentation, crops, y0 degradation.

Rows come from splits.py: dicts with "id", "domain", "image" and "label" (absolute paths).
Full tiles are loaded; cropping happens in train.py AFTER the frozen encoder + H0 have run
on the full tile, so the refiner trains on exactly the features it sees at inference.
"""
import math
import random

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from make_stress import corrupt   # the staff's public corruption recipe (same ranges as the stress set)

ROAD = 3
IGNORE = 0


def load_image(path):
    """RGB float32 in [0, 1], shape (3, H, W). Same preprocessing as predict.py / infer.py."""
    with Image.open(path) as im:
        array = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array.copy()).permute(2, 0, 1)


def load_mask(path):
    """Raw course labels: 0 = no-data (ignored), 3 = road, 1,2,4,5,6,7 = non-road."""
    with Image.open(path) as im:
        raw = torch.from_numpy(np.asarray(im, dtype=np.int64).copy())
    target = (raw == ROAD).float()[None]
    valid = (raw != IGNORE)[None]
    return target, valid


class StressAugment:
    """With probability p, apply one shadow / occlusion / blur corruption to the image.

    Uses make_stress.corrupt, so the corruptions match the leaderboard's stress set
    (20% of the score). Labels are untouched, exactly like the real stress set.
    Training images only; never apply this to validation or evaluation data.
    """
    KINDS = ("shadow", "occlusion", "blur")

    def __init__(self, p=0.3):
        self.p = p

    def __call__(self, image, target, valid):
        if random.random() >= self.p:
            return image, target, valid
        rng = np.random.default_rng(random.getrandbits(63))
        kind = self.KINDS[int(rng.integers(len(self.KINDS)))]
        pil = Image.fromarray(np.rint(image.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        out, _ = corrupt(pil, kind, rng)
        image = torch.from_numpy(np.asarray(out, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
        return image, target, valid


class TileDataset(Dataset):
    """Full tiles from split rows -> (image [3,H,W], target [1,H,W], valid [1,H,W], id)."""

    def __init__(self, rows, transform=None):
        if not rows:
            raise ValueError("TileDataset needs at least one row")
        self.rows = list(rows)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = load_image(row["image"])
        target, valid = load_mask(row["label"])
        if image.shape[-2:] != target.shape[-2:]:
            raise ValueError(f"{row['id']}: image {tuple(image.shape)} vs mask {tuple(target.shape)}")
        if self.transform is not None:
            image, target, valid = self.transform(image, target, valid)
        return image, target, valid, row["id"]


class DemoDataset(Dataset):
    """Random tiles for --demo: checks the code path only."""

    def __init__(self, n=8, size=(64, 80)):
        g = torch.Generator().manual_seed(0)
        self.images = torch.rand(n, 3, *size, generator=g)
        self.targets = (torch.rand(n, 1, *size, generator=g) > 0.8).float()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.images[i], self.targets[i], torch.ones_like(self.targets[i], dtype=torch.bool), f"demo/{i}"


def subset_rows(rows, fraction=1.0, max_images=None, seed=0):
    """Random subset for quick runs, fixed by the seed so the same rows are picked every run."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    n = max(1, round(len(rows) * fraction))
    if max_images is not None:
        n = min(n, max_images)
    if n >= len(rows):
        return list(rows)
    return random.Random(seed).sample(list(rows), n)


def augment_tiles(image, target, valid):
    """Random horizontal flip + 90-degree rotation, independently per tile, before the baseline."""
    square = image.shape[-2] == image.shape[-1]
    out = ([], [], [])
    for i in range(image.shape[0]):
        parts = [image[i], target[i], valid[i]]
        if random.random() < 0.5:
            parts = [x.flip(-1) for x in parts]
        k = random.randrange(4) if square else 2 * random.randrange(2)
        if k:
            parts = [torch.rot90(x, k, dims=(-2, -1)) for x in parts]
        for collected, x in zip(out, parts):
            collected.append(x)
    return tuple(torch.stack(c) for c in out)


def random_crops(features, logits, target, valid, crop, patch):
    """One random crop per tile, aligned so it maps exactly onto the feature grid and patch grid.

    Returns the cropped tensors and offsets [B, 2] = crop's top-left (row, col) in patch cells.
    """
    B, _, H, W = logits.shape
    fh, fw = features.shape[-2:]
    if H % fh or W % fw:
        raise ValueError(f"Feature grid {fh}x{fw} does not evenly divide the image {H}x{W}")
    sy, sx = H // fh, W // fw                             # baseline feature stride
    align = math.lcm(patch, sy, sx)
    ch, cw = min(crop, H) // align * align, min(crop, W) // align * align
    if ch == 0 or cw == 0:
        raise ValueError(f"--crop {crop} is smaller than the required alignment {align}")
    fs, ls, ts, vs, offsets = [], [], [], [], []
    for i in range(B):
        y = random.randrange((H - ch) // align + 1) * align
        x = random.randrange((W - cw) // align + 1) * align
        fs.append(features[i, :, y // sy:(y + ch) // sy, x // sx:(x + cw) // sx])
        ls.append(logits[i, :, y:y + ch, x:x + cw])
        ts.append(target[i, :, y:y + ch, x:x + cw])
        vs.append(valid[i, :, y:y + ch, x:x + cw])
        offsets.append((y // patch, x // patch))
    return (torch.stack(fs), torch.stack(ls), torch.stack(ts), torch.stack(vs),
            torch.tensor(offsets, device=logits.device))


def degrade_logits(logits, prob, patch=16):
    """Randomly make y0 worse for the refiner's INPUT only (labels unchanged).

    Per tile, with probability `prob`, one of:
      coarse  - average-pool to 2x or 4x the patch size, upsample back (blurrier edges)
      holes   - 10-25% of patch cells pushed to 'unsure' (logit * 0.1), so road
                pieces go missing and the refiner must reconnect them
      flips   - 3-10% of patch cells get their logit sign flipped (false road / missed road)
      temp    - logit scale times U(0.3, 1.5) (over/under-confident baseline)
    The refiner is then trained to correct errors larger than the ones a training-set
    y0 makes. Features are left untouched, so the image evidence is still there.
    """
    if prob <= 0:
        return logits
    B, _, H, W = logits.shape
    out = logits.clone()
    h, w = max(1, H // patch), max(1, W // patch)
    for i in range(B):
        if random.random() >= prob:
            continue
        y = out[i:i + 1]
        kind = random.randrange(4)
        if kind == 0:
            k = patch * random.choice((2, 4))
            if H >= k and W >= k:
                y = F.interpolate(F.avg_pool2d(y, k, stride=k, ceil_mode=True), size=(H, W),
                                  mode="bilinear", align_corners=False)
        elif kind in (1, 2):
            frac = random.uniform(0.10, 0.25) if kind == 1 else random.uniform(0.03, 0.10)
            cells = (torch.rand(1, 1, h, w, device=y.device) < frac).float()
            cells = F.interpolate(cells, size=(H, W), mode="nearest")
            factor = 0.1 if kind == 1 else -1.0
            y = y * (1 - cells) + factor * y * cells
        else:
            y = y * random.uniform(0.3, 1.5)
        out[i:i + 1] = y
    return out


# ---- off-grid y0 damage (docs/experiments/attempt10_patch_seams.md) ----
# degrade_logits above damages whole patch cells, so every error the refiner learns to repair is a
# block on the 16-px grid, and so is every repair. The kinds below make the same sorts of errors
# (blur, unsure regions, wrong sign, missed road, false road, over/under-confidence) at any position
# and in road-like shapes.

OFFGRID_KINDS = ("coarse", "unsure", "flip", "gaps", "strokes", "temp")
# Edge-shifting kinds (track K2, after CascadePSP's dilated/eroded training masks): grow or shrink the road
# by 1-4 px inside random blobs. Opt-in via --offgrid-kinds; the default mix above is unchanged.
EDGE_KINDS = ("dilate", "erode")
ALL_KINDS = OFFGRID_KINDS + EDGE_KINDS
_NEED_TARGET = ("gaps", "strokes")


def _soft_blobs(H, W, frac, device):
    """Soft mask in [0, 1] covering about `frac` of the tile with smooth blobs at random places/sizes."""
    s = random.choice((8, 12, 16, 24, 32))                   # blob scale in px (not tied to the patch)
    noise = torch.randn(1, 1, max(2, H // s + 2), max(2, W // s + 2), device=device)
    field = F.interpolate(noise, size=(H + 2 * s, W + 2 * s), mode="bicubic", align_corners=False)
    oy, ox = random.randrange(s), random.randrange(s)        # random phase: no fixed grid
    field = field[..., oy:oy + H, ox:ox + W]
    thr = torch.quantile(field.flatten(), 1 - frac)
    return torch.sigmoid((field - thr) * 4.0)


def _segment_mask(H, W, p0, p1, width, device):
    """1 within width/2 px of the segment p0-p1 (pixel centres), else 0."""
    yy = torch.arange(H, device=device, dtype=torch.float32)[:, None] + 0.5
    xx = torch.arange(W, device=device, dtype=torch.float32)[None, :] + 0.5
    (y0, x0), (y1, x1) = p0, p1
    dy, dx = y1 - y0, x1 - x0
    t = ((yy - y0) * dy + (xx - x0) * dx) / max(dy * dy + dx * dx, 1e-6)
    t = t.clamp(0, 1)
    dist = torch.sqrt((yy - (y0 + t * dy)) ** 2 + (xx - (x0 + t * dx)) ** 2)
    return (dist <= width / 2).float()[None, None]


def offgrid_damage(y, kind, patch=16, target=None):
    """One tile's logits [1, 1, H, W] damaged by one off-grid kind (see OFFGRID_KINDS)."""
    _, _, H, W = y.shape
    dev = y.device
    if kind == "coarse":                                     # blur with the pooling grid at a random offset
        k = patch * random.choice((2, 4))
        if H < k or W < k:
            return y
        oy, ox = random.randrange(k), random.randrange(k)
        p = F.pad(y, (ox, k - ox, oy, k - oy), mode="replicate")
        p = F.interpolate(F.avg_pool2d(p, k, stride=k, ceil_mode=True), size=p.shape[-2:],
                          mode="bilinear", align_corners=False)
        return p[..., oy:oy + H, ox:ox + W]
    if kind == "unsure":                                     # road pieces fade to unsure (blob-shaped holes)
        m = _soft_blobs(H, W, random.uniform(0.10, 0.25), dev)
        return y * (1 - m) + 0.1 * y * m
    if kind == "flip":                                       # wrong sign in blob-shaped regions
        m = _soft_blobs(H, W, random.uniform(0.03, 0.10), dev)
        return y * (1 - 2 * m)
    if kind == "gaps":                                       # missed road: discs cut out of the true road
        road = torch.nonzero(target[0, 0] > 0.5) if target is not None else None
        if road is None or len(road) == 0:
            return offgrid_damage(y, "unsure", patch)
        m = torch.zeros_like(y)
        for _ in range(random.randint(2, 6)):
            cy, cx = road[random.randrange(len(road))].tolist()
            r = random.uniform(6, 20)
            m = torch.maximum(m, _segment_mask(H, W, (cy + 0.5, cx + 0.5), (cy + 0.5, cx + 0.5), 2 * r, dev))
        return y * (1 - m) - y.abs() * m                    # inside the disc: confident non-road
    if kind == "strokes":                                    # false road: thin polylines off the true road
        m = torch.zeros_like(y)
        for _ in range(random.randint(1, 3)):
            pts = [(random.uniform(0, H), random.uniform(0, W)) for _ in range(random.randint(2, 4))]
            width = random.uniform(3, 10)
            for a, b in zip(pts, pts[1:]):
                m = torch.maximum(m, _segment_mask(H, W, a, b, width, dev))
        if target is not None:
            m = m * (target < 0.5).float()
        return y * (1 - m) + y.abs() * random.uniform(0.5, 1.0) * m
    if kind == "temp":
        return y * random.uniform(0.3, 1.5)
    if kind in EDGE_KINDS:                                   # road edges move out (dilate) or in (erode) by r px
        r = random.randint(1, 4)
        k = 2 * r + 1
        if kind == "dilate":
            shifted = F.max_pool2d(y, k, stride=1, padding=r)
        else:
            shifted = -F.max_pool2d(-y, k, stride=1, padding=r)
        m = _soft_blobs(H, W, random.uniform(0.3, 0.8), dev)   # local: different shifts in different places
        return y * (1 - m) + shifted * m
    raise ValueError(f"unknown off-grid kind {kind!r}; choose from {ALL_KINDS}")


def degrade_logits_offgrid(logits, prob, patch=16, target=None, kinds=None, strength=(1.0, 1.0)):
    """Like degrade_logits (same probability per tile, refiner INPUT only, labels unchanged), but with
    off-grid kinds picked uniformly. 'gaps' and 'strokes' need the road target; without it they are
    replaced by the other kinds.

    kinds:    which kinds to draw from (default OFFGRID_KINDS; see also EDGE_KINDS).
    strength: (lo, hi): each damaged tile gets s ~ U(lo, hi) and y + s * (damaged - y), so s = 0 leaves it
              alone and s = 1 is the full damage (the default, unchanged behaviour). A range gives the refiner
              inputs of many qualities (track K2, multi-strength corruption).
    """
    if prob <= 0:
        return logits
    kinds = tuple(kinds) if kinds else OFFGRID_KINDS
    unknown = [k for k in kinds if k not in ALL_KINDS]
    if unknown:
        raise ValueError(f"unknown off-grid kinds {unknown}; choose from {ALL_KINDS}")
    if target is None:
        kinds = tuple(k for k in kinds if k not in _NEED_TARGET) or ("unsure",)
    lo, hi = strength
    full = lo == 1.0 and hi == 1.0
    out = logits.clone()
    for i in range(logits.shape[0]):
        if random.random() >= prob:
            continue
        t = target[i:i + 1] if target is not None else None
        y = out[i:i + 1]
        damaged = offgrid_damage(y, random.choice(kinds), patch, t)
        out[i:i + 1] = damaged if full else y + random.uniform(lo, hi) * (damaged - y)
    return out
