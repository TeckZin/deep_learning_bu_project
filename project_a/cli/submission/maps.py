"""R3 (docs/experiments/DatedDevelopmentPlans/loop_architecture_review.md §5, next_round_plan.md §3): fixed, not learned, error maps of
the current answer y_t, given to tok_y and the dense head as extra input channels.

From the binary road mask b = (y_t > 0), detached, with max-pool morphology only (GPU, no learned weights):
  skeleton   thin centreline of b (morphological skeleton, as the clDice soft skeleton on a binary map)
  endpoints  pixels of the 1-px (Zhang-Suen thinned) skeleton with at most one skeleton neighbour, widened to a
             square (road ends, break ends, isolated specks)
  gaps       closing(b) - b: background that a small closing would turn into road (breaks, narrow gaps)
These change whenever y changes, so every step gets a different input (the loop's later steps otherwise re-read
the same x and E). The channels enter through zero-initialized weights, so a new model starts as the base.
"""
import torch
from torch.nn import functional as F

N_MAPS = 3


def _erode(x):
    return -F.max_pool2d(-x, 3, stride=1, padding=1)


def _dilate(x, radius=1):
    return F.max_pool2d(x, 2 * radius + 1, stride=1, padding=radius)


def skeleton(b, iters):
    """Morphological skeleton of a binary map b [B, 1, H, W] (union of b_k - open(b_k), b_k = k erosions)."""
    skel = F.relu(b - _dilate(_erode(b)))
    for _ in range(iters):
        b = _erode(b)
        delta = F.relu(b - _dilate(_erode(b)))
        skel = skel + F.relu(delta - skel * delta)
    return (skel > 0.5).float()


# Zhang-Suen thinning (1984) as a lookup table over the 8-neighbourhood code; neighbours P2..P9 run clockwise from N.
_OFFSETS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]   # (dy, dx) of P2..P9


def _zs_tables():
    tables = []
    for sub in (0, 1):
        lut = []
        for code in range(256):
            n = [(code >> i) & 1 for i in range(8)]
            b = sum(n)
            a = sum(n[i] == 0 and n[(i + 1) % 8] == 1 for i in range(8))
            p2, p4, p6, p8 = n[0], n[2], n[4], n[6]
            if sub == 0:
                ok = p2 * p4 * p6 == 0 and p4 * p6 * p8 == 0
            else:
                ok = p2 * p4 * p8 == 0 and p2 * p6 * p8 == 0
            lut.append(float(2 <= b <= 6 and a == 1 and ok))
        tables.append(torch.tensor(lut))
    return tables


_ZS = _zs_tables()
_CODE = torch.zeros(1, 1, 3, 3)
for _i, (_dy, _dx) in enumerate(_OFFSETS):
    _CODE[0, 0, 1 + _dy, 1 + _dx] = 2 ** _i


def thin(s, max_iters=8):
    """Zhang-Suen thinning of a binary map (here: the <= 2-px-wide morphological skeleton) to 1-px lines."""
    kernel = _CODE.to(s.device, s.dtype)
    luts = [lut.to(s.device) for lut in _ZS]
    for _ in range(max_iters):
        before = s.sum()
        for lut in luts:
            code = F.conv2d(s, kernel, padding=1).round().long()
            s = s * (1 - lut[code])
        if s.sum() == before:
            break
    return s


def error_maps(logits, iters=15, endpoint_radius=4, gap_radius=4):
    """[B, 1, H, W] logits -> [B, 3, H, W] maps (skeleton, endpoints, gaps) in {0, 1}, float32, no gradient."""
    with torch.no_grad():
        b = (logits.detach().float() > 0).float()
        s = thin(skeleton(b, iters))
        ones = torch.ones(1, 1, 3, 3, device=s.device, dtype=s.dtype)
        neighbours = F.conv2d(s, ones, padding=1) - s
        ends = _dilate(s * (neighbours <= 1).float(), endpoint_radius)        # line ends and isolated specks
        closed = -F.max_pool2d(-_dilate(b, gap_radius), 2 * gap_radius + 1, stride=1, padding=gap_radius)
        gaps = F.relu(closed - b)
        return torch.cat([s, ends, gaps], dim=1)
