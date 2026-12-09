# Example panels: C (SPADE + T2 + imglr3) picked tiles: rural/672, urban/3544, rural/540 (z and K help, both seeds), EMA, fold 0

Made by `project_a/cli/examples.py --share` (3 validation images scored; the full-size PNGs and scores.csv stay with the run on SCC). Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, per image, in percent.

| Mean of per-image quality | K=0 (H0) | K=1 | K=2 | K=4 | K=4, z reset |
|---|---|---|---|---|---|
| All scored images | 34.3 | 54.4 | 61.5 | 64.4 | 58.7 |

This averages each image's own score, so near-empty images count as much as busy ones. The fold metric in the results docs counts pixels over all images together and is different.

How to read a panel (three rows of four tiles):

- Row 1: image, truth (LoveDA classes, road = yellow), prediction at K=0 and K=1.
- Row 2: prediction at K=2, K=4, K=4 with z reset before every step, and how much the road probability changes when z is reset (black = no change, orange = large).
- Row 3: road probability at K=0, 1, 2, 4 (dark purple = 0, yellow = 1).
- Prediction colors: white = road hit, red = false road, blue = missed road, black = background, gray = no-data.

Categories: [ids](#ids)

## Where it helps and where it hurts

Change from H0 (K=0) to K=4, as means of per-image scores. Images with under 1% road are left out of every row but the last; there an empty truth and an empty prediction score 100, so that row mostly measures removed false road. The last column is the share of images that get worse by more than 1 point.

| Group | Images | Quality H0 -> K=4 | IoU | clDice | BIoU | Worse by >1 |
|---|---|---|---|---|---|---|
| Rural | 2 | 38.2 -> 67.2 (**+29.0**) | +29.4 | +29.5 | +27.0 | 0% |
| Urban | 1 | 26.5 -> 59.0 (**+32.5**) | +34.4 | +40.2 | +16.1 | 0% |
| Rural, thin roads (1-3% road) | 1 | 23.5 -> 66.1 (**+42.6**) | +42.1 | +50.3 | +32.4 | 0% |
| Rural, medium roads (3-8% road) | 1 | 52.9 -> 68.2 (**+15.3**) | +16.8 | +8.7 | +21.6 | 0% |
| Urban, medium roads (3-8% road) | 1 | 26.5 -> 59.0 (**+32.5**) | +34.4 | +40.2 | +16.1 | 0% |
| H0 quality 20-40 | 2 | 25.0 -> 62.5 (**+37.5**) | +38.2 | +45.3 | +24.3 | 0% |
| H0 quality 40-60 | 1 | 52.9 -> 68.2 (**+15.3**) | +16.8 | +8.7 | +21.6 | 0% |

## ids

Images chosen by id (the same images for every model compared).

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/672](ids/01_rural_672.jpg) | 52.9 | 60.7 | 63.0 | 68.2 | 57.8 | 68.4 | 90.2 | 34.7 | 0.9 | 3.0 |
| 2 | [urban/3544](ids/02_urban_3544.jpg) | 26.5 | 50.6 | 57.5 | 59.0 | 55.0 | 59.7 | 79.9 | 25.9 | 0.9 | 6.4 |
| 3 | [rural/540](ids/03_rural_540.jpg) | 23.5 | 51.9 | 64.1 | 66.1 | 63.4 | 61.1 | 86.7 | 47.7 | 0.3 | 1.7 |

**1. rural/672**

![rural/672](ids/01_rural_672.jpg)

**2. urban/3544**

![urban/3544](ids/02_urban_3544.jpg)

**3. rural/540**

![rural/540](ids/03_rural_540.jpg)
