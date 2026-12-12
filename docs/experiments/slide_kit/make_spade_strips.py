"""Crop slide-ready SPADE ablation strips from c_spade_ablation_panels.

Per tile: image | truth | plain K4 | state frozen K4 | SPADE off K4 | e_t change (|E4 - E1|).
Writes ../c_spade_ablation_panels/slide_strips/<tile>.png and all_tiles.png.
Usage: python make_spade_strips.py   (needs Pillow, e.g. project_a/cli/.venv)
"""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "c_spade_ablation_panels"
OUT = SRC / "slide_strips"
TILE = 384
ROW_Y = [56, 462, 868, 1274, 1680]  # top of each tile row in the panel jpgs
# (row, col) in the panel grid, caption template
CELLS = [
    ((0, 0), "image"),
    ((0, 1), "truth"),
    ((1, 2), "LITL Refiner K4  q {plain}"),
    ((2, 2), "state frozen at step 1  q {frozen}"),
    ((3, 2), "SPADE off  q {off}"),
    ((4, 1), "how e_t changes, step 1 to 4"),
]
TILES = [  # panel file, tile id, plain, frozen, off (K4 quality, from README.md)
    ("03_urban_2064.jpg", "urban/2064", 71.4, 68.3, 65.7),
    ("05_urban_3520.jpg", "urban/3520", 59.8, 56.1, 52.0),
    ("04_rural_63.jpg", "rural/63", 78.5, 71.8, 70.4),
]
GAP, CAP = 8, 34


def font(size):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def strip(panel, tid, plain, frozen, off):
    src = Image.open(SRC / panel).convert("RGB")
    n = len(CELLS)
    W = n * TILE + (n - 1) * GAP
    out = Image.new("RGB", (W, CAP + TILE), "white")
    d = ImageDraw.Draw(out)
    f = font(20)
    for i, ((r, c), cap) in enumerate(CELLS):
        x = i * (TILE + GAP)
        crop = src.crop((c * TILE, ROW_Y[r], (c + 1) * TILE, ROW_Y[r] + TILE))
        out.paste(crop, (x, CAP))
        d.text((x + 4, 6), cap.format(plain=plain, frozen=frozen, off=off), fill="black", font=f)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    strips = []
    for panel, tid, *q in TILES:
        s = strip(panel, tid, *q)
        s.save(OUT / f"{tid.replace('/', '_')}.png")
        strips.append((tid, s))
    lab = 34
    W = strips[0][1].width
    H = sum(lab + s.height for _, s in strips)
    allimg = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(allimg)
    y = 0
    for tid, s in strips:
        d.text((4, y + 6), tid, fill="black", font=font(22))
        allimg.paste(s, (0, y + lab))
        y += lab + s.height
    allimg.save(OUT / "all_tiles.png")
    for panel, tid, *_ in TILES:
        progression(panel, tid).save(OUT / f"progression_{tid.replace('/', '_')}.png")
    print("wrote", OUT)


METHODS = [(1, "LITL Refiner", "plain"), (2, "state frozen at step 1", "spade_frozen"),
           (3, "SPADE off", "spade_off")]
STEPS = [(0, 1), (1, 2), (2, 4)]  # panel column -> K


def progression(panel, tid):
    """Rows = methods, columns = K1, K2, K4; left column = image / truth / H0 (K0)."""
    q = {r["id"]: r for r in csv.DictReader(open(SRC / "scores.csv"))}[tid]
    src = Image.open(SRC / panel).convert("RGB")
    lw, cap = 230, CAP
    W = lw + 4 * (TILE + GAP)
    H = 40 + 3 * (cap + TILE + GAP)
    out = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(out)
    f = font(20)
    d.text((4, 8), f"{tid}: quality by refinement step K", fill="black", font=font(24))
    left = [((0, 0), "image"), ((0, 1), "truth"), ((0, 2), f"H0 (K0)  q {float(q['q_plain_k0']):.1f}")]
    for i, (row, name, key) in enumerate(METHODS):
        y = 40 + i * (cap + TILE + GAP)
        d.text((4, y + cap + TILE // 2 - 12), name, fill="black", font=f)
        (lr, lc), lcap = left[i]
        x = lw
        out.paste(src.crop((lc * TILE, ROW_Y[lr], (lc + 1) * TILE, ROW_Y[lr] + TILE)), (x, y + cap))
        d.text((x + 4, y + 6), lcap, fill="black", font=f)
        for j, (col, k) in enumerate(STEPS):
            x = lw + (j + 1) * (TILE + GAP)
            out.paste(src.crop((col * TILE, ROW_Y[row], (col + 1) * TILE, ROW_Y[row] + TILE)), (x, y + cap))
            d.text((x + 4, y + 6), f"K{k}  q {float(q[f'q_{key}_k{k}']):.1f}", fill="black", font=f)
    return out


if __name__ == "__main__":
    main()
