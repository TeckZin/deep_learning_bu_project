"""U-Net + SPADE image CNN of model C (same style as make_model_diagram.py): python3 make_cnn_diagram.py <out_dir>.

Numbers from submission/image.py ImageUNet with image.trunk_channels=16,32,48,64, hidden 24, cond_hidden 16, Cz 16:
encoder 116.6k, decoder + 1x1 out 111.6k, SPADE trunk + gamma/beta convs 49.0k = 277k.
"""
import sys

from make_model_diagram import DATA, INK, block, esc, state_stack, thumb

UNET = ("#f5f6f8", "#aab2c0")     # the U-Net itself: muted, the audience knows it
SPADE = "#3b6fd8"                 # the conditioning path: the point of the figure


def level(x, y, w, h, res, ch):
    """One U-Net level: box height ~ resolution, width ~ channels."""
    cy = y + h / 2
    return [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{UNET[0]}" stroke="{UNET[1]}" stroke-width="1.6"/>',
            f'<text x="{x + w / 2}" y="{cy - 2}" class="r">{res}</text>',
            f'<text x="{x + w / 2}" y="{cy + 14}" class="c">{ch} ch</text>']


def line(d, color, width=1.6, marker=None, dash=None):
    m = f' marker-end="url(#{marker})"' if marker else ""
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return [f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="none"{m}{da}/>']


def txt(x, y, s, cls, anchor="start"):
    """Text whose anchor beats the class's CSS text-anchor."""
    return [f'<text x="{x}" y="{y}" class="{cls}" style="text-anchor:{anchor}">{esc(s)}</text>']


def build():
    W, H = 1000, 552
    mk = lambda i, c, n=7: (f'<marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="{n}" markerHeight="{n}" '
                            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
         '<defs>', mk("u", UNET[1]), mk("s", SPADE, 4.5), mk("o", DATA[1], 4), mk("k", INK),
         '<style>',
         '.h{font-size:17px;font-weight:bold;fill:#1a1a1a;text-anchor:middle}',
         '.p{font-size:13.5px;fill:#3b6fd8;font-weight:bold;text-anchor:middle}',
         '.b{font-size:13.5px;fill:#333;text-anchor:middle}',
         '.sub{font-size:13.5px;fill:#555}',
         '.r{font-size:13px;font-weight:bold;fill:#666;text-anchor:middle}',
         '.c{font-size:12px;fill:#888;text-anchor:middle}',
         '.lab{font-size:14px;fill:#444;font-style:italic}',
         '.mut{font-size:13px;fill:#8a93a3;font-style:italic}',
         '.gb{font-size:14.5px;fill:#3b6fd8;font-weight:bold;font-style:italic}',
         '.dl{font-size:13.5px;fill:#a86e00;font-style:italic}',
         '.dt{font-size:15px;fill:#a86e00;font-weight:bold}',
         '.dv{font-size:13.5px;fill:#a86e00;font-weight:bold}',
         '.dd{font-size:13px;fill:#8a6a2e}',
         '.d{font-size:16px;fill:#a86e00;font-weight:bold}',
         '</style></defs>',
         f'<rect width="{W}" height="{H}" fill="#fff"/>']

    # ---- the U (muted): width = 34 + channels, height ~ resolution; decoder mirrors the encoder around x = xc ----
    xc = 324
    enc = [(130, 20, 50, 120), (156, 165, 64, 88), (188, 278, 76, 64)]
    dec = [(2 * xc - x - w, y, w, h) for x, y, w, h in enc]
    bx, by, bw, bh = xc - 48, 368, 96, 48
    names = [("1024²", 16), ("512²", 32), ("256²", 48)]
    for box, (res, ch) in zip(enc + dec, names * 2):
        s += level(*box, res, ch)
    s += level(bx, by, bw, bh, "128²", 64)
    cy = [y + h / 2 for _, y, _, h in enc]
    bcy = by + bh / 2
    a0, a1, a2 = 168, 204, 230                      # encoder arrow x; the decoder mirrors them
    m = lambda x: 2 * xc - x
    for d in (f"M{a0},{enc[0][1] + enc[0][3]} V{enc[1][1] - 2}", f"M{a1},{enc[1][1] + enc[1][3]} V{enc[2][1] - 2}",
              f"M{a2},{enc[2][1] + enc[2][3]} V{bcy} H{bx - 2}", f"M{bx + bw},{bcy} H{m(a2)} V{dec[2][1] + dec[2][3] + 2}",
              f"M{m(a1)},{dec[2][1]} V{dec[1][1] + dec[1][3] + 2}", f"M{m(a0)},{dec[1][1]} V{dec[0][1] + dec[0][3] + 2}"):
        s += line(d, UNET[1], marker="u")
    for (x, y, w, h), (dx, _, _, _), c in zip(enc, dec, cy):
        s += line(f"M{x + w},{c} H{dx - 2}", UNET[1], 1.4, "u", "6 5")
    s += txt(xc, cy[0] - 7, "skip", "mut", "middle")

    # input image and output e_t
    s += [f'<image x="20" y="35" width="90" height="90" href="{thumb("sample_image.png")}"/>',
          '<rect x="20" y="35" width="90" height="90" fill="none" stroke="#8a94a6" stroke-width="1"/>']
    s += txt(65, 145, "image", "b", "middle")
    s += line(f"M110,{cy[0]} H{enc[0][0] - 2}", INK, 1.8, "k")
    ox, oy = dec[0][0] + dec[0][2], cy[0] - 30
    s += line(f"M{ox},{oy} H{W - 30}", INK, 1.8, "k")
    s += txt(760, oy - 9, "e_t", "lab", "middle")
    s += txt(760, oy + 20, "to Tokenizers + Spatial Head", "sub", "middle")

    # ---- SPADE: gamma, beta into the bottleneck and after every decoder up-block ----
    bus = ox + 32
    tx, ty, tw, th = 640, 168, 210, 104
    s += block(tx, ty, tw, th, "trained", "SPADE", params="49k params",
               lines=["one conv on the state,", "pooled to each level"])
    targets = [(cy[0] + 35, ox), (cy[1], dec[1][0] + dec[1][2]), (cy[2], dec[2][0] + dec[2][2])]
    low = by + bh + 34
    s += line(f"M{bus},{targets[0][0]} V{low} H{xc} V{by + bh + 2}", SPADE, 2.6, "s")
    s += line(f"M{tx},{ty + th / 2} H{bus}", SPADE, 2.6)
    s += [f'<circle cx="{bus}" cy="{ty + th / 2}" r="4.5" fill="{SPADE}"/>']
    for yy, xe in targets:
        s += line(f"M{bus},{yy} H{xe + 2}", SPADE, 2.6, "s")
        s += txt(bus + 8, yy - 7, "γ, β", "gb")
    s += txt((xc + bus) / 2, low - 8, "γ, β", "gb", "middle")
    s += txt((xc + bus) / 2, low + 22, "h ← h · (1 + γ) + β   (γ = β = 0 at init)", "b", "middle")

    # ---- carried state: what the SPADE conv projects ----
    fx, fy, fw, fh = 580, 334, 400, 200
    s += [f'<rect x="{fx}" y="{fy}" width="{fw}" height="{fh}" rx="10" fill="#fffaf2" stroke="{DATA[1]}" stroke-width="1.6" stroke-dasharray="7 5"/>']
    s += txt(fx + 18, fy + 30, "carried state at step t", "dt")
    s += line(f"M{tx + tw / 2},{fy} V{ty + th + 2}", DATA[1], 3, "o")
    s += txt(tx + tw / 2 + 10, fy - 20, "18 channels at 1024²", "dl")
    s += state_stack(fx + 22, fy + 68)
    s += txt(fx + 68, fy + 170, "y: 1024² × 1", "dd", "middle") + txt(fx + 68, fy + 187, "z: 256² × 16", "dd", "middle")
    rows = [("p = σ(y_t)", "1 ch", "road probability"),
            ("4p(1 − p)", "1 ch", "uncertainty"),
            ("up(z_t)", "16 ch", "memory, ×4 up")]
    c1, c2, c3 = fx + 140, fx + 238, fx + 284
    for k, (term, ch, desc) in enumerate(rows):
        ry = fy + 76 + 32 * k
        s += txt(c1, ry, term, "dv") + txt(c2, ry, ch, "dd") + txt(c3, ry, desc, "dd")
    s += [f'<path d="M{c1},{fy + 158} H{fx + fw - 18}" stroke="{DATA[1]}" stroke-width="1" opacity="0.5"/>']
    s += txt(c1, fy + 182, "concatenated → SPADE conv", "dl")
    s.append("</svg>")
    return "\n".join(s)


if __name__ == "__main__":
    with open(f"{sys.argv[1]}/unet_spade_cnn.svg", "w") as f:
        f.write(build())
