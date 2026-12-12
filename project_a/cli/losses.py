"""Segmentation losses over valid pixels (no-data pixels excluded). Computed in fp32.

    seg_loss = BCE (optionally edge-weighted) + dice_weight * soft Dice (+ cldice_weight * soft clDice)
               (+ iou_weight * soft IoU + biou_weight * soft Boundary IoU)
               (+ skel_recall_weight * skeleton recall: road missing along the true centreline)
"""
import torch
from torch.nn import functional as F


def edge_band(target, radius=3):
    """1 on pixels within `radius` px of a road edge (both sides), else 0.

    Matches the Boundary IoU band: the metric erodes with a 3x3 square 3 times,
    i.e. a 7x7 square, so radius=3 covers the same pixels.
    """
    k = 2 * radius + 1
    dilated = F.max_pool2d(target, k, stride=1, padding=radius)
    eroded = -F.max_pool2d(-target, k, stride=1, padding=radius)
    return (dilated - eroded).clamp(0, 1)


def _soft_erode(x):
    return -F.max_pool2d(-x, 3, stride=1, padding=1)


def _soft_dilate(x):
    return F.max_pool2d(x, 3, stride=1, padding=1)


def soft_skeleton(x, iters=10):
    """Differentiable skeleton (Shit et al., clDice, CVPR 2021)."""
    skel = F.relu(x - _soft_dilate(_soft_erode(x)))
    for _ in range(iters):
        x = _soft_erode(x)
        delta = F.relu(x - _soft_dilate(_soft_erode(x)))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice_loss(logits, target, valid, iters=10):
    """1 - soft clDice over valid pixels; rewards connected, centred road skeletons."""
    p = logits.float().sigmoid() * valid
    t = target * valid
    sp, st = soft_skeleton(p, iters), soft_skeleton(t, iters)
    tprec = ((sp * t).sum() + 1) / (sp.sum() + 1)
    tsens = ((st * p).sum() + 1) / (st.sum() + 1)
    return 1 - 2 * tprec * tsens / (tprec + tsens)


def skeleton_tube(target, valid, iters=10):
    """Road centreline of the truth, widened to 3 px and kept inside the road. Constant (no gradient)."""
    with torch.no_grad():
        t = target.float() * valid
        return _soft_dilate(soft_skeleton(t, iters)) * t


def skeleton_recall_loss(logits, target, valid, iters=10):
    """1 - share of the true road centreline (3-px tube) that the prediction covers (Skeleton Recall Loss,
    Kirchhoff et al., ECCV 2024; the Tsens half of clDice with the truth's skeleton held fixed).

    Unlike soft clDice it cannot be lowered by holes (docs/experiments/cldice_pinholes.md): the predicted
    skeleton never enters, and raising the road probability anywhere never raises the loss, so a hole on the
    centreline costs and a hole elsewhere is neutral. False road is left to BCE and Dice.
    """
    tube = skeleton_tube(target, valid, iters)
    p = logits.float().sigmoid() * valid
    return 1 - ((tube * p).sum() + 1) / (tube.sum() + 1)


def _soft_jaccard_loss(p, t):
    """1 - soft IoU of two [0, 1] maps, summed over the whole batch (+1 smoothing: bounded, no 0/0)."""
    inter = (p * t).sum()
    return 1 - (inter + 1) / (p.sum() + t.sum() - inter + 1)


def soft_iou_loss(logits, target, valid):
    """1 - soft road IoU over valid pixels (differentiable stand-in for the Road IoU metric)."""
    p = logits.float().sigmoid() * valid
    return _soft_jaccard_loss(p, target * valid)


def _boundary(x, iterations=3):
    """Inner boundary band, as metrics.py: x minus x eroded 3 times by a 3x3 square. In [0, 1] for x in [0, 1]."""
    eroded = x
    for _ in range(iterations):
        eroded = _soft_erode(eroded)
    return x - eroded


def soft_biou_loss(logits, target, valid):
    """1 - soft Boundary IoU over valid pixels: soft IoU of the predicted and true boundary bands.

    Same band as metrics.py (mask minus three 3x3 erosions, for prediction and truth). Soft erosion
    (min-pool) keeps it differentiable; on binary masks it equals the metric up to the frame/ignore margin.
    """
    p = logits.float().sigmoid() * valid
    t = target * valid
    return _soft_jaccard_loss(_boundary(p) * valid, _boundary(t) * valid)


def seg_terms(logits, target, valid, pos_weight=1.0, dice_weight=1.0, edge_weight=1.0,
              cldice_weight=0.0, iou_weight=0.0, biou_weight=0.0, skel_recall_weight=0.0):
    """seg_loss split into its three roles (same weights, same arguments), for gradient diagnostics:
      bce   BCE (+ edge weight) + dice_weight * soft Dice     the per-pixel base
      topo  cldice_weight * soft clDice + skel_recall_weight * skeleton recall   topology / connectivity
      pix   iou_weight * soft IoU + biou_weight * soft BIoU    overlap and edges (skipped without road)
    bce + topo + pix equals seg_loss up to float rounding. A term that is switched off is None."""
    zeros = dict(cldice_weight=0.0, iou_weight=0.0, biou_weight=0.0, skel_recall_weight=0.0)
    terms = {"bce": seg_loss(logits, target, valid, pos_weight, dice_weight, edge_weight, **zeros),
             "topo": None, "pix": None}
    has_road = bool((target * valid).sum() > 0)
    topo = []
    if cldice_weight > 0:
        topo.append(cldice_weight * soft_cldice_loss(logits, target, valid))
    if skel_recall_weight > 0 and has_road:
        topo.append(skel_recall_weight * skeleton_recall_loss(logits, target, valid))
    if topo:
        terms["topo"] = sum(topo)
    pix = []
    if iou_weight > 0 and has_road:
        pix.append(iou_weight * soft_iou_loss(logits, target, valid))
    if biou_weight > 0 and has_road:
        pix.append(biou_weight * soft_biou_loss(logits, target, valid))
    if pix:
        terms["pix"] = sum(pix)
    return terms


def seg_loss(logits, target, valid, pos_weight=1.0, dice_weight=1.0, edge_weight=1.0,
             cldice_weight=0.0, iou_weight=0.0, biou_weight=0.0, skel_recall_weight=0.0):
    """BCE + soft Dice over valid pixels only (no-data pixels excluded). Computed in fp32.

    edge_weight > 1 multiplies the BCE of pixels near road edges (the Boundary IoU band),
    so the model is paid to put edges in the right place. 1.0 = plain BCE.
    iou_weight / biou_weight > 0 add soft IoU / soft Boundary IoU (0 = off, the loss is unchanged).
    skel_recall_weight > 0 adds skeleton_recall_loss (only on batches with road, like the IoU terms).
    """
    logits = logits.float()
    valid = valid.float()
    pw = torch.tensor(pos_weight, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pw)
    weight = valid
    if edge_weight != 1.0:
        weight = valid * (1 + (edge_weight - 1) * edge_band(target))
    bce = (bce * weight).sum() / weight.sum().clamp_min(1.0)
    p = logits.sigmoid() * valid
    t = target * valid
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    loss = bce + dice_weight * dice
    if cldice_weight > 0:
        loss = loss + cldice_weight * soft_cldice_loss(logits, target, valid)
    # Soft IoU terms only when the batch has road: with no road the union is just the background's tiny
    # probabilities, so the loss sits near 1 even for a correct prediction. BCE covers road-free batches.
    has_road = bool(t.sum() > 0)
    if iou_weight > 0 and has_road:
        loss = loss + iou_weight * soft_iou_loss(logits, target, valid)
    if biou_weight > 0 and has_road:
        loss = loss + biou_weight * soft_biou_loss(logits, target, valid)
    if skel_recall_weight > 0 and has_road:
        loss = loss + skel_recall_weight * skeleton_recall_loss(logits, target, valid)
    return loss


def no_harm_loss(logits, previous, target, valid, pos_weight=1.0):
    """--no-harm-weight (loop improvement plan, step 3): mean over valid pixels of relu(BCE(y_t+1) - BCE(y_t)).

    previous = y_t, the answer the step was handed, treated as a constant. Only pixels whose per-pixel
    loss went UP pay, so this adds gradient exactly where a step made things worse (a pixel flipped from
    right to wrong, or lost confidence in the right answer). Pixels it improved or left alone cost nothing.
    """
    logits, previous = logits.float(), previous.detach().float()
    valid = valid.float()
    pw = torch.tensor(pos_weight, device=logits.device)
    now = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pw)
    before = F.binary_cross_entropy_with_logits(previous, target, reduction="none", pos_weight=pw)
    return (F.relu(now - before) * valid).sum() / valid.sum().clamp_min(1.0)
