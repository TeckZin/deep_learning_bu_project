"""Generate the LITL Refiner block diagram (presented model C) as SVG: python3 make_model_diagram.py <out_dir>."""
import base64
import os
import re
import sys

FROZEN = ("#eef0f3", "#8a94a6")
TRAINED = ("#e8f0fe", "#3b6fd8")
DATA = ("#fff1dc", "#d08a00")
TOK = ("#f1edf8", "#7a6aa8")
INK = "#444"


def esc(s):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"_([^\s,)]+)", r'<tspan baseline-shift="sub" font-size="75%">\1</tspan>', s)


def block(x, y, w, h, kind, title, params=None, lines=(), sub=None):
    fill, stroke = {"frozen": FROZEN, "trained": TRAINED, "op": ("#ffffff", "#8a94a6")}[kind]
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="2"/>']
    cx, ty = x + w / 2, y + 30
    out.append(f'<text x="{cx}" y="{ty}" class="h">{esc(title)}</text>')
    ty += 22
    if sub:
        out.append(f'<text x="{cx}" y="{ty}" class="sub">{esc(sub)}</text>')
        ty += 20
    if params:
        out.append(f'<text x="{cx}" y="{ty}" class="p">{esc(params)}</text>')
        ty += 24
    for ln in lines:
        out.append(f'<text x="{cx}" y="{ty}" class="b">{esc(ln)}</text>')
        ty += 18
    return out



def thumb(name):
    """A PNG next to this script as a data URI, so the SVG stays self-contained."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def arrow(d, color=INK, halo=False, head=True, width=1.8):
    out = []
    if halo:
        out.append(f'<path d="{d}" stroke="#fff" stroke-width="8" fill="none"/>')
    m = ' marker-end="url(#a)"' if head and color == INK else (' marker-end="url(#o)"' if head else "")
    out.append(f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="none"{m}/>')
    return out


def label(x, y, s, cls="lab", anchor="start"):
    return [f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{esc(s)}</text>']


def token_stack(x, y):
    """Three offset grids: the token tensor (data, not code)."""
    out = []
    for i in (2, 1, 0):
        ox, oy = x + 9 * i, y - 9 * i
        out.append(f'<rect x="{ox}" y="{oy}" width="60" height="60" fill="{TOK[0]}" stroke="{TOK[1]}" stroke-width="1.6"/>')
    for k in (1, 2, 3):
        out.append(f'<path d="M{x + 15 * k},{y} V{y + 60} M{x},{y + 15 * k} H{x + 60}" stroke="{TOK[1]}" stroke-width="0.8" stroke-dasharray="3 3"/>')
    return out


def state_stack(x, y):
    """Two slabs: y (1 channel) behind z (16 channels)."""
    out = []
    out.append(f'<rect x="{x + 22}" y="{y - 14}" width="70" height="80" fill="{DATA[0]}" stroke="{DATA[1]}" stroke-width="1.6"/>')
    out.append(f'<text x="{x + 80}" y="{y - 1}" class="d">z</text>')
    out.append(f'<rect x="{x}" y="{y}" width="70" height="80" fill="{DATA[0]}" stroke="{DATA[1]}" stroke-width="1.6"/>')
    out.append(f'<text x="{x + 35}" y="{y + 46}" class="d" text-anchor="middle">y</text>')
    return out


def build(option):
    full = option == "A"
    W, H = 1280, 820
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
         '<defs>',
         f'<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>',
         f'<marker id="o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{DATA[1]}"/></marker>',
         '<style>',
         '.h{font-size:17px;font-weight:bold;fill:#1a1a1a;text-anchor:middle}',
         '.sub{font-size:13.5px;fill:#555;text-anchor:middle}',
         '.p{font-size:13.5px;fill:#3b6fd8;font-weight:bold;text-anchor:middle}',
         '.b{font-size:13.5px;fill:#333;text-anchor:middle}',
         '.lab{font-size:14px;fill:#444;font-style:italic}',
         '.dl{font-size:13.5px;fill:#a86e00;font-style:italic}',
         '.tl{font-size:13.5px;fill:#5e4f8c;font-style:italic}',
         '.d{font-size:16px;fill:#a86e00;font-weight:bold}',
         '.leg{font-size:13.5px;fill:#333}',
         '</style></defs>',
         f'<rect width="{W}" height="{H}" fill="#fff"/>']

    # title + legend
    s += [f'<text x="40" y="40" font-size="21" font-weight="bold" fill="#1a1a1a">4.29M trained parameters</text>']
    lx = 790
    s += [f'<rect x="{lx}" y="25" width="16" height="16" rx="3" fill="{FROZEN[0]}" stroke="{FROZEN[1]}" stroke-width="1.6"/>',
          f'<text x="{lx + 22}" y="38" class="leg">frozen</text>',
          f'<rect x="{lx + 90}" y="25" width="16" height="16" rx="3" fill="{TRAINED[0]}" stroke="{TRAINED[1]}" stroke-width="1.6"/>',
          f'<text x="{lx + 112}" y="38" class="leg">trained</text>',
          f'<path d="M{lx + 186},33 H{lx + 214}" stroke="{DATA[1]}" stroke-width="2.6"/>',
          f'<text x="{lx + 222}" y="38" class="leg">carried state (y, z)</text>']

    # ---- top row (run once per image) ----
    ty, th = 80, 96
    s += block(40, 70, 170, 150, "frozen", "Satellite Image")
    s += [f'<image x="85" y="108" width="80" height="80" href="{thumb('sample_image.png')}"/>',
          '<rect x="85" y="108" width="80" height="80" fill="none" stroke="#8a94a6" stroke-width="1"/>']
    s += label(125, 208, "1024 × 1024 × 3", "b")
    if full:
        s += block(280, ty, 300, th, "frozen", "Frozen Encoder (DINOv2)", lines=["ViT-S/14 extracts image features x"])
        s += block(650, ty, 210, th, "frozen", "Initial Head", lines=["makes first road", "prediction y_0"])
        s += block(930, ty, 210, th, "trained", "Memory Init", params="9k params", lines=["initializes memory z_0"])
    else:
        s += block(280, ty, 300, th, "frozen", "Frozen Encoder", sub="DINOv2 ViT-S/14")
        s += block(650, ty, 210, th, "frozen", "Initial Head")
        s += block(930, ty, 210, th, "trained", "Memory Init", params="9k params")
    my = ty + th / 2
    s += arrow(f"M210,{my} H278")
    s += arrow(f"M580,{my} H648")
    s += arrow(f"M860,{my} H928")
    s += label(894, my - 8, "y_0", anchor="middle")
    # x also feeds memory init (over the top)
    s += arrow(f"M540,{ty} V62 H1035 V{ty - 2}")
    s += label(790, 56, "x", anchor="middle")

    # ---- loop frame (L shape; Make Mask sits in the notch, outside) ----
    s += [f'<path d="M30,236 H1120 V560 H730 V752 H30 Z" fill="none" stroke="#3b6fd8" stroke-width="1.8" stroke-dasharray="9 6" rx="10"/>',
          '<text x="1108" y="546" font-size="15" font-weight="bold" fill="#3b6fd8" text-anchor="end">same weights, t = 0 … K−1</text>',
          '<text x="1108" y="526" font-size="13.5" fill="#3b6fd8" text-anchor="end">trained K = 6, scored at K = 4</text>']

    # ---- state wire: one arc from the carried state, split to CNN and tokenizers; y0, z0 join at step 1 ----
    wy = 262
    s += arrow(f"M475,710 V786 H12 V{wy} H1035", color=DATA[1], head=False, width=2.4)
    s += arrow(f"M250,{wy} V{316}", color=DATA[1], width=2.4)
    s += arrow(f"M530,{wy} V{316}", color=DATA[1], width=2.4)
    s += [f'<circle cx="250" cy="{wy}" r="4" fill="{DATA[1]}"/>', f'<circle cx="530" cy="{wy}" r="4" fill="{DATA[1]}"/>']
    s += arrow(f"M755,{ty + th} V{wy - 2}", color=DATA[1], width=2.4)
    s += arrow(f"M1035,{ty + th} V{wy - 2}", color=DATA[1], width=2.4)
    s += label(763, 214, "y_0  (t = 0)", "dl") + label(1043, 214, "z_0  (t = 0)", "dl")
    s += label(270, 256, "y_t, z_t", "dl")
    s += label(250, 778, "y_t+1, z_t+1 → next step", "dl", "middle")

    # frozen inputs into the loop (bridge over the state wire)
    s += arrow("M125,220 V316", halo=True)
    s += label(133, 296, "image")
    s += arrow(f"M430,{ty + th} V316", halo=True)
    s += label(438, 226, "x")

    # ---- middle row ----
    r1, rh = 318, 136
    if full:
        s += block(60, r1, 250, rh, "trained", "Full-Resolution CNN", params="277k params",
                   lines=["per-pixel features e_t", "from the image and current state"])
        s += block(380, r1, 240, rh, "trained", "Tokenizers", params="633k params",
                   lines=["fuses x, e_t, y_t, z_t", "into one token per 16-px patch"])
        s += block(810, r1, 290, rh, "trained", "Transformer Core", params="3.16M params",
                   lines=["4 layers: every patch attends", "to the whole image"])
    else:
        s += block(60, r1, 250, rh, "trained", "Full-Resolution CNN", sub="U-Net + SPADE", params="277k params")
        s += block(380, r1, 240, rh, "trained", "Tokenizers", params="633k params")
        s += block(810, r1, 290, rh, "trained", "Transformer Core", params="3.16M params")
    cy = r1 + rh / 2
    s += arrow(f"M310,{cy} H378")
    s += label(334, cy - 8, "e_t")
    # tokens icon
    s += token_stack(672, cy - 22)
    s += label(705, r1 - 4, "patch tokens", "tl", "middle")
    s += label(705, r1 + rh + 16, "64 × 64 × 256", "tl", "middle")
    s += arrow(f"M620,{cy} H668")
    s += arrow(f"M752,{cy} H808")

    # ---- bottom row ----
    r2, rh2 = 606, 120
    if full:
        s += block(60, r2, 250, rh2, "trained", "Spatial Head", params="214k params",
                   lines=["builds correction dy_t", "and new memory z_t+1"])
    else:
        s += block(60, r2, 250, rh2, "trained", "Spatial Head", params="214k params")
    # E down to the head, core down/left to the head
    s += arrow(f"M140,{r1 + rh} V{r2 - 2}")
    s += label(148, 530, "e_t")
    s += arrow(f"M955,{r1 + rh} V500 H250 V{r2 - 2}")
    s += label(600, 520, "contextualized patch tokens, 64 × 64 × 256", "tl", "middle")

    # carried state icon
    sx, sy = 440, 630
    s += state_stack(sx, sy)
    s += label(485, 600, "carried state", "dl", "middle")
    s += [f'<text x="548" y="632" class="dl">y: 1024 × 1024 × 1</text>',
          f'<text x="548" y="652" class="dl">z: 256 × 256 × 16</text>',
          f'<text x="548" y="676" class="dl" font-weight="bold">{esc("y_t+1 = y_t + dy_t")}</text>']
    s += arrow(f"M310,{r2 + rh2 / 2} H436", color=DATA[1], width=2.4)
    # to Make Mask (outside the loop)
    # Make Mask with a real sample (C s0 EMA, rural/3023 at K=4; thumbnails from make_sample_thumbs.py)
    mx, my_, mw, mh = 860, 600, 240, 150
    s += block(mx, my_, mw, mh, "op", "Make Mask")
    for i, (name, cap) in enumerate((("sample_prob_k4.png", "σ(y_K)"), ("sample_mask_k4.png", "mask"))):
        ix = mx + 24 + i * 124
        s += [f'<image x="{ix}" y="{my_ + 44}" width="68" height="68" href="{thumb(name)}"/>',
              f'<rect x="{ix}" y="{my_ + 44}" width="68" height="68" fill="none" stroke="#8a94a6" stroke-width="1"/>']
        s += label(ix + 34, my_ + 132, cap, "b")
    s += arrow(f"M{mx + 98},{my_ + 78} H{mx + 142}")
    s += label(mx + 120, my_ + 70, "> 0.5", "b")
    s += arrow(f"M532,712 H858")
    s += label(795, 704, "y_K", anchor="middle")

    s.append("</svg>")
    return "\n".join(s)


if __name__ == "__main__":
    out_dir = sys.argv[1]
    with open(f"{out_dir}/litl_refiner_architecture.svg", "w") as f:
        f.write(build("A"))
