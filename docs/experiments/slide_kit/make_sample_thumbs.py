"""Crop the input image and Make Mask thumbnails for make_model_diagram.py from C's example tile rural/3023 (s0, EMA):
sigma(y_K) = road probability at K=4, mask = K=4 prediction (white hit + red false road = predicted road).
Run with project_a/cli/.venv/bin/python (needs Pillow): python make_sample_thumbs.py"""
import numpy as np
from PIL import Image

SRC = "../attempt11_spade_t2lr3_e80_ema_examples/improves/02_rural_3023.jpg"
TILE, SIZE = 384, 192                       # panel tiles are 384 px; rows start at y = 56, 462, 868
im = Image.open(SRC).convert("RGB")
prob = im.crop((3 * TILE, 868, 4 * TILE, 868 + TILE))          # row 3, col 4: road probability, K=4
pred = np.asarray(im.crop((TILE, 462, 2 * TILE, 462 + TILE))).astype(int)   # row 2, col 2: prediction, K=4
r, g, b = pred[..., 0], pred[..., 1], pred[..., 2]
road = ((r > 170) & (g > 170) & (b > 170)) | ((r > 170) & (g < 120) & (b < 120))
mask = Image.fromarray((road * 255).astype(np.uint8))
im.crop((0, 56, TILE, 56 + TILE)).resize((SIZE, SIZE), Image.LANCZOS).save("sample_image.png")   # row 1, col 1: RGB
prob.resize((SIZE, SIZE), Image.LANCZOS).save("sample_prob_k4.png")
mask.resize((SIZE, SIZE), Image.LANCZOS).save("sample_mask_k4.png")
