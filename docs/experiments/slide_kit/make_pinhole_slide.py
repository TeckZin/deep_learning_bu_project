"""Slide 6 figure: clDice in the loss encourages pinhole predictions (urban/3663, fold 0).

Panels (zoomed crop): image | prediction with 1-px holes + its Zhang skeleton | same mask, holes filled + skeleton.
The skeleton is drawn in red; holes force it to branch out to and ring each one, all inside the road.
Writes pinhole_skeleton_strip.png (figure only) and pinhole_slide.png (full 16:9 slide).
Inputs: project_a/cli/weights/eval/pinhole_example (local mirror of runs/eval/pinhole_example on SCC).
Usage: project_a/cli/.venv/bin/python make_pinhole_slide.py   (needs numpy, Pillow, scikit-image)
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.morphology import skeletonize

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "project_a/cli/weights/eval/pinhole_example"
Y, X, S, UP = 571, 928, 96, 4  # same crop as cldice_pinholes/urban_3663_zoom.png, upscaled
PANEL = S * UP
GAP, CAP = 12, 70
RED = (230, 40, 40)

# urban/3663 full-tile scores, pinhole_example/README.md (course metrics.py)
TILE = {
    "holes": dict(q=67.31, cl=91.49, prec=84.77, biou=2.89),
    "filled": dict(q=59.29, cl=62.12, prec=45.05, biou=5.71),
}


def font(size, bold=False):
    names = ["/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for f in names:
        try:
            return ImageFont.truetype(f, size, index=1 if bold and f.endswith(".ttc") else 0)
        except OSError:
            pass
    return ImageFont.load_default()


def load():
    img = np.asarray(Image.open(SRC / "png/urban_3663_image.png").convert("RGB"))
    p = np.load(SRC / "pinholes/probabilities/urban/3663.npy") > 0.5
    f = np.load(SRC / "filled/probabilities/urban/3663.npy") > 0.5
    return img, p, f


def overlay(mask, skel):
    rgb = np.where(mask[..., None], 235, 25).astype(np.uint8).repeat(3, axis=2)
    rgb[skel] = RED
    return rgb


def up(a):
    return Image.fromarray(a[Y:Y + S, X:X + S]).resize((PANEL, PANEL), Image.NEAREST)


def strip(img, p, f):
    sp, sf = skeletonize(p, method="zhang"), skeletonize(f, method="zhang")
    n_holes, n_sp, n_sf = int((f & ~p).sum()), int(sp.sum()), int(sf.sum())
    h, fl = TILE["holes"], TILE["filled"]
    cells = [
        (up(img), ["Image (urban/3663, zoom)", ""]),
        (up(overlay(p, sp)), [f"With {n_holes} one-pixel holes",
                              f"quality {h['q']:.1f}   clDice {h['cl']:.1f}   BIoU {h['biou']:.1f}"]),
        (up(overlay(f, sf)), ["Same mask, holes filled",
                              f"quality {fl['q']:.1f}   clDice {fl['cl']:.1f}   BIoU {fl['biou']:.1f}"]),
    ]
    W = 3 * PANEL + 2 * GAP
    out = Image.new("RGB", (W, CAP + PANEL + 44), "white")
    d = ImageDraw.Draw(out)
    for i, (im, (t1, t2)) in enumerate(cells):
        x = i * (PANEL + GAP)
        out.paste(im, (x, CAP))
        d.text((x + 2, 4), t1, fill="black", font=font(24, bold=True))
        d.text((x + 2, 36), t2, fill=(60, 60, 60), font=font(20))
    d.text((PANEL + GAP + 2, CAP + PANEL + 10),
           f"red = Zhang skeleton.  Full tile: {n_sp:,} px with holes, {n_sf:,} px filled",
           fill=(60, 60, 60), font=font(19))
    return out, n_sp / n_sf


def slide(fig, ratio):
    W, H, M = 1920, 1080, 70
    s = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(s)
    d.text((M, 40), "clDice in the loss encourages pinhole predictions", fill="black", font=font(54, bold=True))
    d.line((M, 120, W - M, 120), fill=(200, 200, 200), width=2)
    fig = fig.resize((int(fig.width * 1.12), int(fig.height * 1.12)), Image.LANCZOS)
    s.paste(fig, ((W - fig.width) // 2, 145))

    top = 145 + fig.height + 34
    bullets = [
        ("Why:", "the skeleton must reach and ring every hole, all inside the road,"),
        ("", f"so it counts as precise skeleton ({ratio:.1f}x more skeleton, precision 45 -> 85)."),
        ("Training:", "holes lower the total loss 2.6%, though BCE, Dice, IoU and BIoU all get worse."),
        ("Scale:", "clDice-trained models: ~124k holes on 839 fold-0 tiles. Labels: 582."),
        ("Fix:", "loss = BCE (edge x4) + 0.25 Dice, no clDice."),
    ]
    y = top
    for head, text in bullets:
        if head:
            d.text((M, y), head, fill=RED, font=font(28, bold=True))
        d.text((M + 150, y), text, fill="black", font=font(28))
        y += 46

    # fold-0 table (reeval, mean of 2 seeds; slide_kit README section 6)
    rows = [("", "Score", "clDice", "BIoU", "Holes"),
            ("with clDice", "59.91", "81.2", "12.7", "123,741"),
            ("without (B0)", "59.47", "76.3", "16.3", "1,109")]
    cols = [0, 210, 320, 430, 530]
    tx, ty = 1240, top + 6
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            d.text((tx + cols[c], ty + r * 46), cell, fill="black",
                   font=font(26, bold=(r == 0 or c == 0)))
    d.line((tx, ty + 38, tx + 650, ty + 38), fill=(160, 160, 160), width=2)
    d.text((tx, ty + 3 * 46 + 6), "fold 0, 2 seeds; holes at K1 (s0)", fill=(110, 110, 110), font=font(20))
    return s


def main():
    fig, ratio = strip(*load())
    fig.save(HERE / "pinhole_skeleton_strip.png")
    slide(fig, ratio).save(HERE / "pinhole_slide.png")
    print("wrote pinhole_skeleton_strip.png, pinhole_slide.png")


if __name__ == "__main__":
    main()
