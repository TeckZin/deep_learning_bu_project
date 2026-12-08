"""examples.py: random category, --ids, --crop and --tiles (outstanding_diagnostics.md A2)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import random
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image

import examples as ex

H = W = 64


def rows(n=40):
    rng = random.Random(1)
    return [{"id": f"urban/{i}", "road_frac": 0.005 if i % 5 == 0 else 0.05, "q_k0": rng.random(),
             "q_k1": rng.random(), "q_k4": rng.random(), "z_flip": rng.random()} for i in range(n)]


def fake_outputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(H, W, generator=g) for k in ("k0", "k1", "k2", "k3", "k4", "reset")}


def fake_inputs():
    image = torch.rand(1, 3, H, W)
    labels = np.random.default_rng(0).integers(0, 8, (H, W))
    return image, labels


class Choose(unittest.TestCase):
    def test_random_is_seeded_and_order_free(self):
        r = rows()
        a = [x["id"] for x in ex.choose(r, 6, 0.01, seed=3)["random"]]
        b = [x["id"] for x in ex.choose(list(reversed(r)), 6, 0.01, seed=3)["random"]]
        c = [x["id"] for x in ex.choose(r, 6, 0.01, seed=4)["random"]]
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(set(a)), 6)

    def test_random_respects_min_road(self):
        picked = ex.choose(rows(), 50, 0.01)["random"]
        self.assertEqual(len(picked), 32)  # 40 images, 8 with too little road
        self.assertTrue(all(x["road_frac"] >= 0.01 for x in picked))

    def test_old_categories_unchanged(self):
        self.assertEqual(list(ex.choose(rows(), 6, 0.01)), list(ex.CATEGORIES))
        self.assertEqual(ex.CATEGORIES[:6], ("worst", "best", "improves", "no_gain", "late", "uses_z"))


class Parse(unittest.TestCase):
    def test_crop(self):
        self.assertEqual(ex.parse_crop("1,2,30,40"), (1, 2, 30, 40))
        for bad in ("1,2,3", "a,b,c,d", "-1,0,4,4", "0,0,0,4"):
            with self.assertRaises(argparse.ArgumentTypeError):
                ex.parse_crop(bad)

    def test_ids_list_and_file(self):
        self.assertEqual(ex.parse_ids("urban/1, rural/2"), ["urban/1", "rural/2"])
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "ids.txt"
            f.write_text("# picked by C2\nurban/1\n\nrural/2  # z helps\n")
            self.assertEqual(ex.parse_ids(str(f)), ["urban/1", "rural/2"])

    def test_crop_array(self):
        a = np.arange(H * W).reshape(H, W)
        self.assertEqual(ex.crop_array(a, (4, 8, 10, 6)).shape, (6, 10))
        self.assertEqual(ex.crop_array(a, (4, 8, 10, 6))[0, 0], a[8, 4])
        self.assertEqual(tuple(ex.crop_array(torch.zeros(1, 3, H, W), (0, 0, 5, 7)).shape), (1, 3, 7, 5))
        with self.assertRaises(ValueError):
            ex.crop_array(a, (60, 0, 10, 10))


class Drawing(unittest.TestCase):
    def test_tiles_native_and_cropped(self):
        image, labels = fake_inputs()
        outputs = fake_outputs()
        with tempfile.TemporaryDirectory() as d:
            names = ex.write_tiles(Path(d) / "full", image, labels, outputs)
            expected = {"image", "truth", "reset", "zdiff"} | {f"{p}k{k}" for p in ("", "mask_", "prob_") for k in ex.KS}
            self.assertEqual(set(names), expected)
            f = ex.math.ceil(ex.MIN_TILE / H)              # 64 px test images are enlarged by a whole factor
            self.assertEqual(Image.open(Path(d) / "full" / "k4.png").size, (W * f, H * f))

            names = ex.write_tiles(Path(d) / "crop", image, labels, outputs, crop=(8, 16, 32, 16))
            self.assertIn("image_box", names)
            self.assertEqual(Image.open(Path(d) / "crop" / "image_box.png").size, (W, H))
            f = ex.math.ceil(ex.MIN_TILE / 32)
            self.assertEqual(Image.open(Path(d) / "crop" / "mask_k1.png").size, (32 * f, 16 * f))

    def test_tile_pixels_match_crop(self):
        image, labels = fake_inputs()
        outputs = fake_outputs()
        crop = (8, 16, 32, 16)
        with tempfile.TemporaryDirectory() as d:
            ex.MIN_TILE, old = 1, ex.MIN_TILE              # no enlargement: compare pixel for pixel
            try:
                ex.write_tiles(Path(d), image, labels, outputs, crop)
            finally:
                ex.MIN_TILE = old
            mask = np.asarray(Image.open(Path(d) / "mask_k4.png"))
            x, y, w, h = crop
            want = (outputs["k4"].numpy()[y:y + h, x:x + w] > 0) & (labels[y:y + h, x:x + w] != 0)
            self.assertTrue(np.array_equal(mask[..., 0] == 255, want))
            self.assertTrue(np.all(mask[labels[y:y + h, x:x + w] == 0] == 90))

    def test_panel_same_size_with_crop(self):
        image, labels = fake_inputs()
        outputs = fake_outputs()
        row = {"id": "urban/1", "iou_k4": 1, "cldice_k4": 2, "biou_k4": 3, "road_frac": 0.1,
               "q_reset": 4, "z_flip": 5, **{f"q_k{k}": k for k in ex.KS}}
        full = ex.panel(row, image, labels, outputs)
        crop = ex.panel(row, image, labels, outputs, (0, 0, 40, 20))
        self.assertEqual(full.size, crop.size)


class RunImage(unittest.TestCase):
    def test_outputs(self):
        class Base:
            def __call__(self, image):
                return image.mean(1, keepdim=True), torch.zeros(1, 1, H, W)

        class Model:
            def initialize(self, f, y0):
                return torch.zeros(())

            def step(self, f, state, y):
                return state + 1, y + state + 1

        out = ex.run_image(Model(), Base(), torch.rand(1, 3, H, W))
        self.assertEqual(set(out), {"k0", "k1", "k2", "k3", "k4", "reset"})
        self.assertEqual(float(out["k4"][0, 0]), 1 + 2 + 3 + 4)     # memory carried
        self.assertEqual(float(out["reset"][0, 0]), 4)               # state reset before every step


if __name__ == "__main__":
    unittest.main()
