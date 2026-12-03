# Same images, three runs: B0 vs K2b vs cap2 (fold 0)

Runs (seed 1 of each, `refiner_best`, all with the same H0):

| Name | Run | Recipe | Fold quality K=1 / K=4 |
|---|---|---|---|
| B0 | `fdzeolla-attempt11-d025-s1` | edge 4 + dice 0.25, no clDice | 59.47 / 59.60 |
| K2b (submitted) | `fdzeolla-attempt11-b0-k2str-s1` | B0 + `--damage-strength 0.25,1` | 59.53 / 60.04 |
| cap2 | `fdzeolla-attempt11-b0-cap2-s1` | B0 + `head.dy_cap` 2 (each step may move a logit by at most 2) | 58.75 / 59.97 |

**Question:** cap2 has the largest gain from steps 2-4 (K1 -> K4). Is that real late refinement, or catch-up from a step 1 held back by the cap?

Made by `code/fdzeolla/diag/compare.py` on SCC (job 9080370) from each run's `examples/scores.csv` (per-image quality at K=0/1/2/4, 839 fold-0 images). Statistics use the 527 images with at least 1% road. Per-run galleries: [B0](../attempt11_b0_examples/README.md), [K2b](../attempt11_k2b_examples/README.md), [cap2](../attempt11_cap2_examples/README.md); curves in `attempt11_*_curves/`.

## Numbers

Mean of per-image quality (images with >= 1% road). This weighs every image equally, unlike the fold metric above, which pools pixels; the two can rank runs differently.

| Run | K=0 | K=1 | K=2 | K=4 | Step 1 gain | Step 2 gain | Steps 3-4 gain |
|---|---|---|---|---|---|---|---|
| B0 | 52.4 | 58.3 | 58.7 | 58.9 | +5.87 | +0.44 | +0.11 |
| K2b | 52.4 | 57.4 | 57.7 | 57.9 | +4.97 | +0.31 | +0.24 |
| cap2 | 52.4 | 56.1 | 57.7 | 58.1 | +3.69 | +1.57 | +0.38 |

Catch-up test on cap2's 50 images with the largest K1 -> K4 gain:

| | Mean |
|---|---|
| cap2 gain K1 -> K4 | +15.9 |
| cap2 K=1 minus K2b K=1 | -8.6 |
| cap2 K=4 minus K2b K=1 | +7.3 |
| cap2 K=4 minus K2b K=4 | +5.1 |

All road images, cap2 vs K2b at K=4: cap2 better by > 1 point on 208, worse on 169, mean +0.12. Of cap2's 208 wins, 131 were already ahead at K=1 (mean gap K=1 +1.4, K=4 +5.2), 77 were behind at K=1.

Whole-image wipe-outs (quality < 1 at K=4 where H0 scored > 10): B0 0, K2b 3 (all urban, already at K=1), cap2 5 (4 urban, removed during steps 2-4). Cost to the per-image mean: 0, 0.18, 0.43.

## Reading

- **cap2's late gain is mostly catch-up.** On its top-50 late images cap2 starts 8.6 points behind K2b at K=1 and gains 15.9 over steps 2-4. It does end +5.1 above K2b at K=4 on those images, but they were selected for cap2 gaining, so this is biased in cap2's favor; over all road images the K=4 difference is +0.12, i.e. a tie with more variance.
- Steps 2-4 add +1.95 for cap2 vs +0.55 for K2b, but cap2's step 1 adds 1.28 less. The panels show the mechanism: at K=1 cap2's probability map still looks like H0 (faint, mostly missed road) and K=2/4 fill it in (e.g. `cap2_late` #1 urban/2378).
- Of cap2's 208 wins over K2b, 131 were already level or ahead at K=1; the 77 that were behind at K=1 are the only candidates for real late fixes.
- cap2 can also *delete* road over steps 2-4 (see `k2b_beats_cap2`: urban/1572 and rural/2697 go to ~0 by K=4). K2b's failures happen at step 1 instead (urban/1449, urban/1947).
- B0 vs K2b: on road images B0 is ahead per image (58.9 vs 57.9 at K=4), yet K2b wins the pooled fold metric (60.04 vs 59.60). By road density (K2b minus B0 at K=4, all 839 images): near-empty images (< 1% road) rural +8.1, urban +5.2 (K2b removes false road); dense rural (> 8%) +2.3; thin roads (1-3%) rural -2.3, urban -2.9; urban medium/dense about -1 / 0. K2b, trained on stronger damage, deletes road more readily: that pays where the road is false and costs on thin real roads (see `b0_beats_k2b`).

## How to read a panel

- Row 1: image, truth (LoveDA classes, road = yellow), H0 prediction (K=0, the same for all runs), H0 road probability.
- Rows 2-4: one run each (B0, K2b, cap2): prediction at K=1, K=2, K=4, and that run's road probability at K=1 (dark purple 0, yellow 1).
- Prediction colors: white = road hit, red = false road, blue = missed road, black = background, gray = no-data. `q` = per-image quality.

Sets: [cap2_late](#cap2_late), [cap2_beats_k2b](#cap2_beats_k2b), [k2b_beats_cap2](#k2b_beats_cap2), [k2b_beats_b0](#k2b_beats_b0), [b0_beats_k2b](#b0_beats_k2b)

## cap2_late

cap2's largest K1 -> K4 gains (its own `late` category).

| # | Image | Road % | H0 | B0 K1/K2/K4 | K2b K1/K2/K4 | cap2 K1/K2/K4 |
|---|---|---|---|---|---|---|
| 1 | [urban/2378](cap2_late/01_urban_2378.jpg) | 4.1 | 1.5 | 58.6/56.2/56.0 | 57.5/62.2/62.5 | 18.8/44.2/65.0 |
| 2 | [urban/1669](cap2_late/02_urban_1669.jpg) | 7.7 | 3.1 | 32.3/36.1/36.1 | 39.9/38.3/38.7 | 1.7/13.8/41.3 |
| 3 | [rural/2708](cap2_late/03_rural_2708.jpg) | 1.4 | 0.0 | 51.2/50.3/49.8 | 0.0/0.0/0.0 | 9.1/40.2/48.5 |
| 4 | [rural/3023](cap2_late/04_rural_3023.jpg) | 1.0 | 9.3 | 10.4/26.3/34.1 | 49.2/54.8/56.6 | 7.9/26.9/47.1 |
| 5 | [rural/2614](cap2_late/05_rural_2614.jpg) | 1.0 | 0.9 | 38.7/36.9/41.4 | 5.4/7.2/21.4 | 5.0/10.9/36.7 |
| 6 | [rural/81](cap2_late/06_rural_81.jpg) | 1.1 | 39.0 | 34.1/33.1/35.6 | 19.9/18.5/19.7 | 50.5/68.2/78.4 |

**1. urban/2378**

![urban/2378](cap2_late/01_urban_2378.jpg)

**2. urban/1669**

![urban/1669](cap2_late/02_urban_1669.jpg)

**3. rural/2708**

![rural/2708](cap2_late/03_rural_2708.jpg)

**4. rural/3023**

![rural/3023](cap2_late/04_rural_3023.jpg)

**5. rural/2614**

![rural/2614](cap2_late/05_rural_2614.jpg)

**6. rural/81**

![rural/81](cap2_late/06_rural_81.jpg)

## cap2_beats_k2b

Largest cap2 K=4 minus K2b K=4.

| # | Image | Road % | H0 | B0 K1/K2/K4 | K2b K1/K2/K4 | cap2 K1/K2/K4 |
|---|---|---|---|---|---|---|
| 1 | [rural/81](cap2_beats_k2b/01_rural_81.jpg) | 1.1 | 39.0 | 34.1/33.1/35.6 | 19.9/18.5/19.7 | 50.5/68.2/78.4 |
| 2 | [rural/2708](cap2_beats_k2b/02_rural_2708.jpg) | 1.4 | 0.0 | 51.2/50.3/49.8 | 0.0/0.0/0.0 | 9.1/40.2/48.5 |
| 3 | [rural/2996](cap2_beats_k2b/03_rural_2996.jpg) | 1.5 | 58.7 | 62.4/69.0/70.8 | 31.5/40.9/45.5 | 69.7/73.6/75.2 |
| 4 | [urban/1586](cap2_beats_k2b/04_urban_1586.jpg) | 2.5 | 53.4 | 55.9/56.9/59.2 | 38.7/37.4/37.2 | 56.2/57.8/60.9 |
| 5 | [urban/2014](cap2_beats_k2b/05_urban_2014.jpg) | 5.2 | 38.8 | 42.7/45.2/46.1 | 38.1/37.8/35.1 | 48.5/56.2/56.9 |
| 6 | [rural/540](cap2_beats_k2b/06_rural_540.jpg) | 1.7 | 23.5 | 42.9/44.0/44.9 | 33.5/32.0/35.2 | 39.3/47.5/55.9 |

**1. rural/81**

![rural/81](cap2_beats_k2b/01_rural_81.jpg)

**2. rural/2708**

![rural/2708](cap2_beats_k2b/02_rural_2708.jpg)

**3. rural/2996**

![rural/2996](cap2_beats_k2b/03_rural_2996.jpg)

**4. urban/1586**

![urban/1586](cap2_beats_k2b/04_urban_1586.jpg)

**5. urban/2014**

![urban/2014](cap2_beats_k2b/05_urban_2014.jpg)

**6. rural/540**

![rural/540](cap2_beats_k2b/06_rural_540.jpg)

## k2b_beats_cap2

Largest K2b K=4 minus cap2 K=4.

| # | Image | Road % | H0 | B0 K1/K2/K4 | K2b K1/K2/K4 | cap2 K1/K2/K4 |
|---|---|---|---|---|---|---|
| 1 | [urban/1572](k2b_beats_cap2/01_urban_1572.jpg) | 1.1 | 47.6 | 72.8/72.4/68.9 | 70.9/77.1/77.8 | 41.7/25.4/0.0 |
| 2 | [rural/2697](k2b_beats_cap2/02_rural_2697.jpg) | 11.1 | 76.0 | 59.2/49.8/20.8 | 71.3/70.6/72.7 | 61.0/33.4/0.4 |
| 3 | [rural/3052](k2b_beats_cap2/03_rural_3052.jpg) | 1.7 | 38.2 | 44.5/46.5/49.5 | 51.9/52.1/51.7 | 27.7/18.8/15.2 |
| 4 | [rural/2887](k2b_beats_cap2/04_rural_2887.jpg) | 1.9 | 36.4 | 64.0/66.9/67.6 | 66.5/66.6/67.0 | 33.7/36.3/32.5 |
| 5 | [urban/1734](k2b_beats_cap2/05_urban_1734.jpg) | 5.7 | 7.1 | 16.5/19.4/21.1 | 27.4/32.7/32.5 | 6.7/6.1/5.4 |
| 6 | [urban/2117](k2b_beats_cap2/06_urban_2117.jpg) | 3.5 | 43.0 | 38.9/45.8/57.9 | 58.2/60.7/62.4 | 36.7/35.3/37.9 |

**1. urban/1572**

![urban/1572](k2b_beats_cap2/01_urban_1572.jpg)

**2. rural/2697**

![rural/2697](k2b_beats_cap2/02_rural_2697.jpg)

**3. rural/3052**

![rural/3052](k2b_beats_cap2/03_rural_3052.jpg)

**4. rural/2887**

![rural/2887](k2b_beats_cap2/04_rural_2887.jpg)

**5. urban/1734**

![urban/1734](k2b_beats_cap2/05_urban_1734.jpg)

**6. urban/2117**

![urban/2117](k2b_beats_cap2/06_urban_2117.jpg)

## k2b_beats_b0

Largest K2b K=4 minus B0 K=4.

| # | Image | Road % | H0 | B0 K1/K2/K4 | K2b K1/K2/K4 | cap2 K1/K2/K4 |
|---|---|---|---|---|---|---|
| 1 | [rural/2697](k2b_beats_b0/01_rural_2697.jpg) | 11.1 | 76.0 | 59.2/49.8/20.8 | 71.3/70.6/72.7 | 61.0/33.4/0.4 |
| 2 | [rural/3023](k2b_beats_b0/02_rural_3023.jpg) | 1.0 | 9.3 | 10.4/26.3/34.1 | 49.2/54.8/56.6 | 7.9/26.9/47.1 |
| 3 | [urban/1747](k2b_beats_b0/03_urban_1747.jpg) | 1.1 | 40.0 | 61.6/42.7/34.5 | 53.8/57.2/55.5 | 51.5/51.3/45.4 |
| 4 | [urban/1933](k2b_beats_b0/04_urban_1933.jpg) | 14.7 | 56.0 | 42.3/41.2/36.8 | 53.7/54.0/52.9 | 53.3/47.5/39.6 |
| 5 | [rural/408](k2b_beats_b0/05_rural_408.jpg) | 1.2 | 31.8 | 30.8/25.2/29.7 | 44.9/44.6/44.5 | 32.6/33.0/32.9 |
| 6 | [urban/1628](k2b_beats_b0/06_urban_1628.jpg) | 3.0 | 17.7 | 19.8/11.6/11.4 | 26.9/25.4/25.5 | 13.4/9.3/7.0 |

**1. rural/2697**

![rural/2697](k2b_beats_b0/01_rural_2697.jpg)

**2. rural/3023**

![rural/3023](k2b_beats_b0/02_rural_3023.jpg)

**3. urban/1747**

![urban/1747](k2b_beats_b0/03_urban_1747.jpg)

**4. urban/1933**

![urban/1933](k2b_beats_b0/04_urban_1933.jpg)

**5. rural/408**

![rural/408](k2b_beats_b0/05_rural_408.jpg)

**6. urban/1628**

![urban/1628](k2b_beats_b0/06_urban_1628.jpg)

## b0_beats_k2b

Largest B0 K=4 minus K2b K=4.

| # | Image | Road % | H0 | B0 K1/K2/K4 | K2b K1/K2/K4 | cap2 K1/K2/K4 |
|---|---|---|---|---|---|---|
| 1 | [urban/1947](b0_beats_k2b/01_urban_1947.jpg) | 1.6 | 22.0 | 45.5/54.5/59.9 | 0.0/0.0/0.0 | 12.1/0.0/0.0 |
| 2 | [rural/2708](b0_beats_k2b/02_rural_2708.jpg) | 1.4 | 0.0 | 51.2/50.3/49.8 | 0.0/0.0/0.0 | 9.1/40.2/48.5 |
| 3 | [urban/1449](b0_beats_k2b/03_urban_1449.jpg) | 1.9 | 51.9 | 36.1/40.1/39.4 | 0.0/0.0/0.0 | 49.8/18.7/0.6 |
| 4 | [rural/2639](b0_beats_k2b/04_rural_2639.jpg) | 1.6 | 0.0 | 24.3/29.8/38.3 | 0.0/0.0/0.0 | 0.0/1.3/4.6 |
| 5 | [urban/2039](b0_beats_k2b/05_urban_2039.jpg) | 3.7 | 13.0 | 53.2/60.2/57.9 | 3.1/16.4/20.8 | 9.7/7.1/15.3 |
| 6 | [urban/2365](b0_beats_k2b/06_urban_2365.jpg) | 6.1 | 30.7 | 37.4/39.3/41.1 | 13.9/9.2/10.7 | 16.2/6.4/0.1 |

**1. urban/1947**

![urban/1947](b0_beats_k2b/01_urban_1947.jpg)

**2. rural/2708**

![rural/2708](b0_beats_k2b/02_rural_2708.jpg)

**3. urban/1449**

![urban/1449](b0_beats_k2b/03_urban_1449.jpg)

**4. rural/2639**

![rural/2639](b0_beats_k2b/04_rural_2639.jpg)

**5. urban/2039**

![urban/2039](b0_beats_k2b/05_urban_2039.jpg)

**6. urban/2365**

![urban/2365](b0_beats_k2b/06_urban_2365.jpg)
