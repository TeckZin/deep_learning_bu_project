# Same images, 8 runs: Same images, 8 runs: attempt7 to C (SPADE + T2 + imglr3, EMA)

Made by `project_a/cli/diag/compare_runs.py` from each run's `examples/scores.csv` (per-image quality at K=0/1/2/4, 839 fold-0 images). Statistics use the 527 images with at least 1% road. Per-image means, so they differ from the pixel-pooled fold metric.

| Name | Run (weights) |
|---|---|
| a7 | `fdzeolla-attempt10-arch7/refiner_best` |
| a10 | `fdzeolla-attempt10/refiner_best` |
| B0 | `fdzeolla-attempt11-d025/refiner_best` |
| K2b | `fdzeolla-attempt11-b0-k2str/refiner_best` |
| K2b-e80 | `fdzeolla-attempt11-k2b-e80/refiner_best` |
| T2-e80-ema | `fdzeolla-attempt11-k2b-t2-e80/refiner_ema` |
| imglr3-e80-ema | `fdzeolla-attempt11-k2b-t2-imglr3-e80/refiner_ema` |
| spade-t2lr3-ema | `fdzeolla-attempt11-k2b-t2-unetmid-spade-imglr3-e80/refiner_ema` |

## Numbers

| Run | K=0 | K=1 | K=2 | K=4 | K1->K2 | K2->K4 | IoU K4 | clDice K4 | BIoU K4 |
|---|---|---|---|---|---|---|---|---|---|
| a7 | 52.43 | 55.42 | 55.43 | 55.39 | +0.00 | -0.04 | 59.19 | 78.42 | 11.33 |
| a10 | 52.43 | 57.88 | 58.20 | 58.28 | +0.33 | +0.07 | 62.49 | 80.63 | 14.23 |
| B0 | 52.43 | 57.19 | 57.65 | 57.71 | +0.46 | +0.06 | 62.73 | 76.60 | 16.82 |
| K2b | 52.43 | 57.16 | 57.68 | 57.81 | +0.52 | +0.13 | 62.87 | 76.72 | 16.79 |
| K2b-e80 | 52.43 | 58.40 | 59.09 | 59.14 | +0.69 | +0.05 | 64.40 | 78.01 | 17.68 |
| T2-e80-ema | 52.43 | 58.76 | 59.43 | 59.62 | +0.68 | +0.19 | 64.94 | 78.36 | 18.21 |
| imglr3-e80-ema | 52.43 | 58.48 | 59.30 | 59.61 | +0.82 | +0.31 | 64.71 | 78.57 | 18.43 |
| spade-t2lr3-ema | 52.43 | 58.75 | 59.56 | 59.98 | +0.81 | +0.42 | 65.00 | 79.28 | 18.47 |

Against the base (a7), per image at K=4. 'At K1 already' = of those images, how many already had the same sign of difference at K=1 (a lead from step 1, not from steps 2-4).

| Run | Mean K4 diff | Urban | Rural | Wins > 1 (at K1 already) | Losses > 1 (at K1 already) |
|---|---|---|---|---|---|
| a10 | +2.89 | +1.93 | +4.26 | 327 (320) | 78 (76) |
| B0 | +2.32 | +0.58 | +4.81 | 312 (297) | 136 (131) |
| K2b | +2.42 | +1.18 | +4.20 | 323 (311) | 139 (135) |
| K2b-e80 | +3.75 | +1.56 | +6.88 | 348 (334) | 121 (114) |
| T2-e80-ema | +4.24 | +2.77 | +6.33 | 355 (338) | 115 (108) |
| imglr3-e80-ema | +4.22 | +2.50 | +6.68 | 366 (345) | 114 (108) |
| spade-t2lr3-ema | +4.59 | +2.85 | +7.08 | 367 (353) | 105 (101) |

Panels: top row = image, truth, H0 (K=0) errors, H0 probability; one row per run = K=1, K=2, K=4 errors and the K=4 road probability. White = hit, red = false road, blue = missed, gray = no-data.

Categories: [a10_late](#a10_late), [a10_beats_a7](#a10_beats_a7), [a7_beats_a10](#a7_beats_a10), [B0_late](#b0_late), [B0_beats_a7](#b0_beats_a7), [a7_beats_B0](#a7_beats_b0), [K2b_late](#k2b_late), [K2b_beats_a7](#k2b_beats_a7), [a7_beats_K2b](#a7_beats_k2b), [K2b-e80_late](#k2b-e80_late), [K2b-e80_beats_a7](#k2b-e80_beats_a7), [a7_beats_K2b-e80](#a7_beats_k2b-e80), [T2-e80-ema_late](#t2-e80-ema_late), [T2-e80-ema_beats_a7](#t2-e80-ema_beats_a7), [a7_beats_T2-e80-ema](#a7_beats_t2-e80-ema), [imglr3-e80-ema_late](#imglr3-e80-ema_late), [imglr3-e80-ema_beats_a7](#imglr3-e80-ema_beats_a7), [a7_beats_imglr3-e80-ema](#a7_beats_imglr3-e80-ema), [spade-t2lr3-ema_late](#spade-t2lr3-ema_late), [spade-t2lr3-ema_beats_a7](#spade-t2lr3-ema_beats_a7), [a7_beats_spade-t2lr3-ema](#a7_beats_spade-t2lr3-ema), [a7_late](#a7_late)

## a10_late

Largest K=1 -> K=4 gain of a10 (where its steps 2-4 matter most).

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1449](a10_late/01_urban_1449.jpg) | 52.2 / 51.4 | 0.9 / 25.0 | 2.0 / 0.0 | 0.1 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 2 | [urban/2378](a10_late/02_urban_2378.jpg) | 0.0 / 0.0 | 45.8 / 59.7 | 61.5 / 62.1 | 58.0 / 55.4 | 61.6 / 68.8 | 57.2 / 59.4 | 56.0 / 57.1 | 60.9 / 62.8 |
| 3 | [urban/2039](a10_late/03_urban_2039.jpg) | 2.0 / 0.0 | 29.2 / 37.4 | 19.5 / 20.3 | 0.0 / 0.0 | 0.0 / 0.0 | 10.1 / 4.0 | 17.8 / 26.7 | 0.0 / 0.0 |
| 4 | [urban/1464](a10_late/04_urban_1464.jpg) | 30.7 / 32.9 | 9.5 / 17.7 | 0.0 / 0.0 | 3.5 / 0.0 | 39.2 / 49.9 | 0.0 / 0.0 | 0.0 / 0.0 | 24.5 / 33.6 |
| 5 | [urban/3934](a10_late/05_urban_3934.jpg) | 27.9 / 27.8 | 31.2 / 37.6 | 32.5 / 29.6 | 29.5 / 29.0 | 33.7 / 31.2 | 24.8 / 33.2 | 24.2 / 24.3 | 1.1 / 3.3 |
| 6 | [rural/1322](a10_late/06_rural_1322.jpg) | 61.8 / 61.7 | 66.2 / 72.4 | 71.0 / 69.5 | 32.7 / 32.5 | 39.1 / 57.1 | 66.5 / 75.1 | 68.6 / 76.2 | 73.0 / 74.8 |

**1. urban/1449**

![urban/1449](a10_late/01_urban_1449.jpg)

**2. urban/2378**

![urban/2378](a10_late/02_urban_2378.jpg)

**3. urban/2039**

![urban/2039](a10_late/03_urban_2039.jpg)

**4. urban/1464**

![urban/1464](a10_late/04_urban_1464.jpg)

**5. urban/3934**

![urban/3934](a10_late/05_urban_3934.jpg)

**6. rural/1322**

![rural/1322](a10_late/06_rural_1322.jpg)

## a10_beats_a7

Largest K=4 lead of a10 over a7, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2378](a10_beats_a7/01_urban_2378.jpg) | 0.0 / 0.0 | 45.8 / 59.7 | 61.5 / 62.1 | 58.0 / 55.4 | 61.6 / 68.8 | 57.2 / 59.4 | 56.0 / 57.1 | 60.9 / 62.8 |
| 2 | [rural/2697](a10_beats_a7/02_rural_2697.jpg) | 48.7 / 37.6 | 77.0 / 76.0 | 80.0 / 79.0 | 66.7 / 69.1 | 79.0 / 79.2 | 79.8 / 79.9 | 80.1 / 80.7 | 81.3 / 84.6 |
| 3 | [urban/1669](a10_beats_a7/03_urban_1669.jpg) | 1.0 / 0.6 | 32.3 / 38.0 | 35.6 / 35.4 | 40.0 / 42.5 | 29.1 / 30.8 | 31.6 / 29.0 | 42.4 / 40.2 | 24.8 / 21.3 |
| 4 | [urban/2039](a10_beats_a7/04_urban_2039.jpg) | 2.0 / 0.0 | 29.2 / 37.4 | 19.5 / 20.3 | 0.0 / 0.0 | 0.0 / 0.0 | 10.1 / 4.0 | 17.8 / 26.7 | 0.0 / 0.0 |
| 5 | [rural/3023](a10_beats_a7/05_rural_3023.jpg) | 9.5 / 12.4 | 43.8 / 44.3 | 38.4 / 45.2 | 38.8 / 44.5 | 57.4 / 50.8 | 46.2 / 48.9 | 40.1 / 41.9 | 59.3 / 63.0 |
| 6 | [urban/1947](a10_beats_a7/06_urban_1947.jpg) | 5.7 / 0.0 | 25.6 / 27.1 | 17.9 / 26.8 | 49.0 / 56.9 | 64.4 / 61.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |

**1. urban/2378**

![urban/2378](a10_beats_a7/01_urban_2378.jpg)

**2. rural/2697**

![rural/2697](a10_beats_a7/02_rural_2697.jpg)

**3. urban/1669**

![urban/1669](a10_beats_a7/03_urban_1669.jpg)

**4. urban/2039**

![urban/2039](a10_beats_a7/04_urban_2039.jpg)

**5. rural/3023**

![rural/3023](a10_beats_a7/05_rural_3023.jpg)

**6. urban/1947**

![urban/1947](a10_beats_a7/06_urban_1947.jpg)

## a7_beats_a10

Largest K=4 lead of a7 over a10, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/3306](a7_beats_a10/01_rural_3306.jpg) | 54.9 / 53.7 | 23.0 / 18.1 | 32.9 / 39.9 | 14.8 / 14.7 | 47.4 / 53.2 | 9.5 / 10.6 | 53.3 / 59.1 | 9.9 / 10.4 |
| 2 | [rural/645](a7_beats_a10/02_rural_645.jpg) | 57.5 / 57.5 | 26.7 / 30.3 | 48.7 / 44.3 | 42.8 / 40.8 | 47.8 / 44.1 | 50.6 / 50.1 | 61.3 / 70.1 | 58.9 / 66.4 |
| 3 | [urban/1449](a7_beats_a10/03_urban_1449.jpg) | 52.2 / 51.4 | 0.9 / 25.0 | 2.0 / 0.0 | 0.1 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 4 | [urban/1933](a7_beats_a10/04_urban_1933.jpg) | 59.2 / 59.1 | 34.1 / 34.1 | 30.5 / 31.7 | 32.0 / 29.8 | 44.6 / 36.9 | 58.4 / 58.4 | 48.8 / 46.2 | 49.8 / 46.9 |
| 5 | [rural/408](a7_beats_a10/05_rural_408.jpg) | 61.4 / 63.5 | 44.5 / 44.3 | 32.1 / 27.6 | 0.0 / 0.0 | 29.5 / 28.2 | 0.0 / 0.0 | 18.4 / 6.9 | 66.1 / 64.7 |
| 6 | [urban/3868](a7_beats_a10/06_urban_3868.jpg) | 72.4 / 72.8 | 59.6 / 57.2 | 55.8 / 49.0 | 69.8 / 70.8 | 48.0 / 52.5 | 57.6 / 60.9 | 65.5 / 61.5 | 54.4 / 55.7 |

**1. rural/3306**

![rural/3306](a7_beats_a10/01_rural_3306.jpg)

**2. rural/645**

![rural/645](a7_beats_a10/02_rural_645.jpg)

**3. urban/1449**

![urban/1449](a7_beats_a10/03_urban_1449.jpg)

**4. urban/1933**

![urban/1933](a7_beats_a10/04_urban_1933.jpg)

**5. rural/408**

![rural/408](a7_beats_a10/05_rural_408.jpg)

**6. urban/3868**

![urban/3868](a7_beats_a10/06_urban_3868.jpg)

## B0_late

Largest K=1 -> K=4 gain of B0 (where its steps 2-4 matter most).

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2996](B0_late/01_rural_2996.jpg) | 48.0 / 47.2 | 45.1 / 46.4 | 51.7 / 67.1 | 23.8 / 20.3 | 22.4 / 24.4 | 4.6 / 0.0 | 24.3 / 22.1 | 18.8 / 27.0 |
| 2 | [urban/2117](B0_late/02_urban_2117.jpg) | 45.6 / 45.7 | 49.8 / 51.3 | 47.8 / 58.0 | 36.0 / 44.1 | 61.2 / 64.5 | 57.6 / 60.3 | 58.8 / 66.1 | 63.3 / 65.8 |
| 3 | [urban/2064](B0_late/03_urban_2064.jpg) | 60.9 / 61.9 | 56.7 / 56.1 | 45.6 / 55.5 | 51.9 / 55.9 | 62.8 / 64.5 | 59.5 / 61.5 | 45.0 / 50.7 | 68.8 / 71.4 |
| 4 | [rural/2614](B0_late/04_rural_2614.jpg) | 9.6 / 6.5 | 0.0 / 0.0 | 9.8 / 19.3 | 0.0 / 0.0 | 2.1 / 10.0 | 6.0 / 6.8 | 9.7 / 20.9 | 0.0 / 0.0 |
| 5 | [urban/1947](B0_late/05_urban_1947.jpg) | 5.7 / 0.0 | 25.6 / 27.1 | 17.9 / 26.8 | 49.0 / 56.9 | 64.4 / 61.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 6 | [rural/3306](B0_late/06_rural_3306.jpg) | 54.9 / 53.7 | 23.0 / 18.1 | 32.9 / 39.9 | 14.8 / 14.7 | 47.4 / 53.2 | 9.5 / 10.6 | 53.3 / 59.1 | 9.9 / 10.4 |

**1. rural/2996**

![rural/2996](B0_late/01_rural_2996.jpg)

**2. urban/2117**

![urban/2117](B0_late/02_urban_2117.jpg)

**3. urban/2064**

![urban/2064](B0_late/03_urban_2064.jpg)

**4. rural/2614**

![rural/2614](B0_late/04_rural_2614.jpg)

**5. urban/1947**

![urban/1947](B0_late/05_urban_1947.jpg)

**6. rural/3306**

![rural/3306](B0_late/06_rural_3306.jpg)

## B0_beats_a7

Largest K=4 lead of B0 over a7, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2378](B0_beats_a7/01_urban_2378.jpg) | 0.0 / 0.0 | 45.8 / 59.7 | 61.5 / 62.1 | 58.0 / 55.4 | 61.6 / 68.8 | 57.2 / 59.4 | 56.0 / 57.1 | 60.9 / 62.8 |
| 2 | [rural/2697](B0_beats_a7/02_rural_2697.jpg) | 48.7 / 37.6 | 77.0 / 76.0 | 80.0 / 79.0 | 66.7 / 69.1 | 79.0 / 79.2 | 79.8 / 79.9 | 80.1 / 80.7 | 81.3 / 84.6 |
| 3 | [rural/1349](B0_beats_a7/03_rural_1349.jpg) | 21.6 / 27.4 | 54.8 / 52.6 | 67.5 / 62.9 | 70.4 / 71.4 | 58.8 / 56.1 | 59.8 / 54.7 | 58.9 / 54.6 | 58.4 / 55.8 |
| 4 | [urban/1669](B0_beats_a7/04_urban_1669.jpg) | 1.0 / 0.6 | 32.3 / 38.0 | 35.6 / 35.4 | 40.0 / 42.5 | 29.1 / 30.8 | 31.6 / 29.0 | 42.4 / 40.2 | 24.8 / 21.3 |
| 5 | [rural/3023](B0_beats_a7/05_rural_3023.jpg) | 9.5 / 12.4 | 43.8 / 44.3 | 38.4 / 45.2 | 38.8 / 44.5 | 57.4 / 50.8 | 46.2 / 48.9 | 40.1 / 41.9 | 59.3 / 63.0 |
| 6 | [rural/2708](B0_beats_a7/06_rural_2708.jpg) | 0.0 / 0.0 | 0.0 / 0.0 | 21.9 / 28.1 | 47.4 / 54.9 | 61.9 / 70.0 | 53.5 / 60.2 | 52.5 / 80.5 | 16.2 / 17.4 |

**1. urban/2378**

![urban/2378](B0_beats_a7/01_urban_2378.jpg)

**2. rural/2697**

![rural/2697](B0_beats_a7/02_rural_2697.jpg)

**3. rural/1349**

![rural/1349](B0_beats_a7/03_rural_1349.jpg)

**4. urban/1669**

![urban/1669](B0_beats_a7/04_urban_1669.jpg)

**5. rural/3023**

![rural/3023](B0_beats_a7/05_rural_3023.jpg)

**6. rural/2708**

![rural/2708](B0_beats_a7/06_rural_2708.jpg)

## a7_beats_B0

Largest K=4 lead of a7 over B0, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1449](a7_beats_B0/01_urban_1449.jpg) | 52.2 / 51.4 | 0.9 / 25.0 | 2.0 / 0.0 | 0.1 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 2 | [rural/408](a7_beats_B0/02_rural_408.jpg) | 61.4 / 63.5 | 44.5 / 44.3 | 32.1 / 27.6 | 0.0 / 0.0 | 29.5 / 28.2 | 0.0 / 0.0 | 18.4 / 6.9 | 66.1 / 64.7 |
| 3 | [urban/1572](a7_beats_B0/03_urban_1572.jpg) | 39.6 / 36.4 | 63.9 / 47.1 | 6.4 / 1.2 | 62.8 / 58.5 | 60.5 / 57.6 | 76.2 / 74.8 | 69.8 / 71.1 | 60.0 / 29.8 |
| 4 | [urban/1464](a7_beats_B0/04_urban_1464.jpg) | 30.7 / 32.9 | 9.5 / 17.7 | 0.0 / 0.0 | 3.5 / 0.0 | 39.2 / 49.9 | 0.0 / 0.0 | 0.0 / 0.0 | 24.5 / 33.6 |
| 5 | [rural/2830](a7_beats_B0/05_rural_2830.jpg) | 43.0 / 42.6 | 28.1 / 27.9 | 10.8 / 12.1 | 35.1 / 31.5 | 0.4 / 12.7 | 33.1 / 34.3 | 16.9 / 26.7 | 30.3 / 30.2 |
| 6 | [urban/1678](a7_beats_B0/06_urban_1678.jpg) | 74.2 / 74.4 | 67.1 / 68.3 | 55.0 / 46.7 | 52.3 / 57.7 | 71.2 / 68.0 | 70.7 / 69.8 | 66.1 / 66.4 | 53.9 / 54.3 |

**1. urban/1449**

![urban/1449](a7_beats_B0/01_urban_1449.jpg)

**2. rural/408**

![rural/408](a7_beats_B0/02_rural_408.jpg)

**3. urban/1572**

![urban/1572](a7_beats_B0/03_urban_1572.jpg)

**4. urban/1464**

![urban/1464](a7_beats_B0/04_urban_1464.jpg)

**5. rural/2830**

![rural/2830](a7_beats_B0/05_rural_2830.jpg)

**6. urban/1678**

![urban/1678](a7_beats_B0/06_urban_1678.jpg)

## K2b_late

Largest K=1 -> K=4 gain of K2b (where its steps 2-4 matter most).

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/3046](K2b_late/01_rural_3046.jpg) | 68.3 / 68.5 | 72.1 / 73.4 | 73.4 / 73.9 | 48.5 / 69.4 | 29.3 / 33.4 | 74.2 / 73.5 | 35.1 / 55.4 | 71.6 / 71.5 |
| 2 | [rural/2711](K2b_late/02_rural_2711.jpg) | 58.8 / 58.8 | 57.3 / 60.1 | 55.4 / 56.4 | 43.4 / 54.1 | 51.0 / 56.4 | 50.7 / 58.6 | 52.2 / 60.4 | 62.3 / 62.0 |
| 3 | [urban/3785](K2b_late/03_urban_3785.jpg) | 66.4 / 66.7 | 69.0 / 70.7 | 66.8 / 67.6 | 54.8 / 65.4 | 63.3 / 62.2 | 67.6 / 73.7 | 70.8 / 73.2 | 69.7 / 72.9 |
| 4 | [urban/2267](K2b_late/04_urban_2267.jpg) | 36.1 / 35.2 | 39.9 / 41.7 | 25.6 / 30.1 | 29.7 / 39.3 | 34.1 / 29.4 | 37.1 / 30.7 | 19.9 / 22.5 | 38.1 / 44.3 |
| 5 | [rural/2661](K2b_late/05_rural_2661.jpg) | 55.0 / 54.6 | 51.9 / 52.6 | 53.5 / 57.9 | 46.3 / 55.5 | 56.4 / 59.8 | 61.6 / 63.6 | 62.2 / 62.8 | 59.5 / 63.7 |
| 6 | [urban/1734](K2b_late/06_urban_1734.jpg) | 12.2 / 14.0 | 13.2 / 14.1 | 12.0 / 13.8 | 16.5 / 25.2 | 24.3 / 23.5 | 24.3 / 23.2 | 24.2 / 23.2 | 10.2 / 15.0 |

**1. rural/3046**

![rural/3046](K2b_late/01_rural_3046.jpg)

**2. rural/2711**

![rural/2711](K2b_late/02_rural_2711.jpg)

**3. urban/3785**

![urban/3785](K2b_late/03_urban_3785.jpg)

**4. urban/2267**

![urban/2267](K2b_late/04_urban_2267.jpg)

**5. rural/2661**

![rural/2661](K2b_late/05_rural_2661.jpg)

**6. urban/1734**

![urban/1734](K2b_late/06_urban_1734.jpg)

## K2b_beats_a7

Largest K=4 lead of K2b over a7, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1947](K2b_beats_a7/01_urban_1947.jpg) | 5.7 / 0.0 | 25.6 / 27.1 | 17.9 / 26.8 | 49.0 / 56.9 | 64.4 / 61.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 2 | [urban/2378](K2b_beats_a7/02_urban_2378.jpg) | 0.0 / 0.0 | 45.8 / 59.7 | 61.5 / 62.1 | 58.0 / 55.4 | 61.6 / 68.8 | 57.2 / 59.4 | 56.0 / 57.1 | 60.9 / 62.8 |
| 3 | [rural/2708](K2b_beats_a7/03_rural_2708.jpg) | 0.0 / 0.0 | 0.0 / 0.0 | 21.9 / 28.1 | 47.4 / 54.9 | 61.9 / 70.0 | 53.5 / 60.2 | 52.5 / 80.5 | 16.2 / 17.4 |
| 4 | [rural/81](K2b_beats_a7/04_rural_81.jpg) | 28.7 / 30.4 | 28.6 / 29.0 | 33.0 / 33.9 | 77.8 / 80.2 | 41.7 / 51.0 | 81.5 / 83.3 | 82.7 / 83.9 | 82.7 / 83.4 |
| 5 | [rural/1349](K2b_beats_a7/05_rural_1349.jpg) | 21.6 / 27.4 | 54.8 / 52.6 | 67.5 / 62.9 | 70.4 / 71.4 | 58.8 / 56.1 | 59.8 / 54.7 | 58.9 / 54.6 | 58.4 / 55.8 |
| 6 | [urban/1669](K2b_beats_a7/06_urban_1669.jpg) | 1.0 / 0.6 | 32.3 / 38.0 | 35.6 / 35.4 | 40.0 / 42.5 | 29.1 / 30.8 | 31.6 / 29.0 | 42.4 / 40.2 | 24.8 / 21.3 |

**1. urban/1947**

![urban/1947](K2b_beats_a7/01_urban_1947.jpg)

**2. urban/2378**

![urban/2378](K2b_beats_a7/02_urban_2378.jpg)

**3. rural/2708**

![rural/2708](K2b_beats_a7/03_rural_2708.jpg)

**4. rural/81**

![rural/81](K2b_beats_a7/04_rural_81.jpg)

**5. rural/1349**

![rural/1349](K2b_beats_a7/05_rural_1349.jpg)

**6. urban/1669**

![urban/1669](K2b_beats_a7/06_urban_1669.jpg)

## a7_beats_K2b

Largest K=4 lead of a7 over K2b, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/408](a7_beats_K2b/01_rural_408.jpg) | 61.4 / 63.5 | 44.5 / 44.3 | 32.1 / 27.6 | 0.0 / 0.0 | 29.5 / 28.2 | 0.0 / 0.0 | 18.4 / 6.9 | 66.1 / 64.7 |
| 2 | [urban/1449](a7_beats_K2b/02_urban_1449.jpg) | 52.2 / 51.4 | 0.9 / 25.0 | 2.0 / 0.0 | 0.1 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 3 | [urban/3878](a7_beats_K2b/03_urban_3878.jpg) | 45.8 / 46.9 | 44.5 / 49.0 | 20.4 / 22.7 | 6.8 / 4.8 | 14.6 / 14.3 | 0.0 / 0.1 | 0.0 / 0.0 | 20.9 / 25.5 |
| 4 | [rural/3306](a7_beats_K2b/04_rural_3306.jpg) | 54.9 / 53.7 | 23.0 / 18.1 | 32.9 / 39.9 | 14.8 / 14.7 | 47.4 / 53.2 | 9.5 / 10.6 | 53.3 / 59.1 | 9.9 / 10.4 |
| 5 | [urban/1464](a7_beats_K2b/05_urban_1464.jpg) | 30.7 / 32.9 | 9.5 / 17.7 | 0.0 / 0.0 | 3.5 / 0.0 | 39.2 / 49.9 | 0.0 / 0.0 | 0.0 / 0.0 | 24.5 / 33.6 |
| 6 | [urban/1933](a7_beats_K2b/06_urban_1933.jpg) | 59.2 / 59.1 | 34.1 / 34.1 | 30.5 / 31.7 | 32.0 / 29.8 | 44.6 / 36.9 | 58.4 / 58.4 | 48.8 / 46.2 | 49.8 / 46.9 |

**1. rural/408**

![rural/408](a7_beats_K2b/01_rural_408.jpg)

**2. urban/1449**

![urban/1449](a7_beats_K2b/02_urban_1449.jpg)

**3. urban/3878**

![urban/3878](a7_beats_K2b/03_urban_3878.jpg)

**4. rural/3306**

![rural/3306](a7_beats_K2b/04_rural_3306.jpg)

**5. urban/1464**

![urban/1464](a7_beats_K2b/05_urban_1464.jpg)

**6. urban/1933**

![urban/1933](a7_beats_K2b/06_urban_1933.jpg)

## K2b-e80_late

Largest K=1 -> K=4 gain of K2b-e80 (where its steps 2-4 matter most).

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2639](K2b-e80_late/01_rural_2639.jpg) | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 14.7 / 37.8 | 42.5 / 45.9 | 0.0 / 0.0 | 0.0 / 0.0 |
| 2 | [rural/1322](K2b-e80_late/02_rural_1322.jpg) | 61.8 / 61.7 | 66.2 / 72.4 | 71.0 / 69.5 | 32.7 / 32.5 | 39.1 / 57.1 | 66.5 / 75.1 | 68.6 / 76.2 | 73.0 / 74.8 |
| 3 | [rural/2830](K2b-e80_late/03_rural_2830.jpg) | 43.0 / 42.6 | 28.1 / 27.9 | 10.8 / 12.1 | 35.1 / 31.5 | 0.4 / 12.7 | 33.1 / 34.3 | 16.9 / 26.7 | 30.3 / 30.2 |
| 4 | [urban/1464](K2b-e80_late/04_urban_1464.jpg) | 30.7 / 32.9 | 9.5 / 17.7 | 0.0 / 0.0 | 3.5 / 0.0 | 39.2 / 49.9 | 0.0 / 0.0 | 0.0 / 0.0 | 24.5 / 33.6 |
| 5 | [rural/925](K2b-e80_late/05_rural_925.jpg) | 57.6 / 57.5 | 68.7 / 71.0 | 69.0 / 70.3 | 61.5 / 57.7 | 63.4 / 72.8 | 58.6 / 59.1 | 54.4 / 50.9 | 64.9 / 74.0 |
| 6 | [rural/81](K2b-e80_late/06_rural_81.jpg) | 28.7 / 30.4 | 28.6 / 29.0 | 33.0 / 33.9 | 77.8 / 80.2 | 41.7 / 51.0 | 81.5 / 83.3 | 82.7 / 83.9 | 82.7 / 83.4 |

**1. rural/2639**

![rural/2639](K2b-e80_late/01_rural_2639.jpg)

**2. rural/1322**

![rural/1322](K2b-e80_late/02_rural_1322.jpg)

**3. rural/2830**

![rural/2830](K2b-e80_late/03_rural_2830.jpg)

**4. urban/1464**

![urban/1464](K2b-e80_late/04_urban_1464.jpg)

**5. rural/925**

![rural/925](K2b-e80_late/05_rural_925.jpg)

**6. rural/81**

![rural/81](K2b-e80_late/06_rural_81.jpg)

## K2b-e80_beats_a7

Largest K=4 lead of K2b-e80 over a7, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2708](K2b-e80_beats_a7/01_rural_2708.jpg) | 0.0 / 0.0 | 0.0 / 0.0 | 21.9 / 28.1 | 47.4 / 54.9 | 61.9 / 70.0 | 53.5 / 60.2 | 52.5 / 80.5 | 16.2 / 17.4 |
| 2 | [urban/2378](K2b-e80_beats_a7/02_urban_2378.jpg) | 0.0 / 0.0 | 45.8 / 59.7 | 61.5 / 62.1 | 58.0 / 55.4 | 61.6 / 68.8 | 57.2 / 59.4 | 56.0 / 57.1 | 60.9 / 62.8 |
| 3 | [urban/1947](K2b-e80_beats_a7/03_urban_1947.jpg) | 5.7 / 0.0 | 25.6 / 27.1 | 17.9 / 26.8 | 49.0 / 56.9 | 64.4 / 61.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 4 | [rural/2697](K2b-e80_beats_a7/04_rural_2697.jpg) | 48.7 / 37.6 | 77.0 / 76.0 | 80.0 / 79.0 | 66.7 / 69.1 | 79.0 / 79.2 | 79.8 / 79.9 | 80.1 / 80.7 | 81.3 / 84.6 |
| 5 | [rural/3023](K2b-e80_beats_a7/05_rural_3023.jpg) | 9.5 / 12.4 | 43.8 / 44.3 | 38.4 / 45.2 | 38.8 / 44.5 | 57.4 / 50.8 | 46.2 / 48.9 | 40.1 / 41.9 | 59.3 / 63.0 |
| 6 | [rural/2639](K2b-e80_beats_a7/06_rural_2639.jpg) | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 14.7 / 37.8 | 42.5 / 45.9 | 0.0 / 0.0 | 0.0 / 0.0 |

**1. rural/2708**

![rural/2708](K2b-e80_beats_a7/01_rural_2708.jpg)

**2. urban/2378**

![urban/2378](K2b-e80_beats_a7/02_urban_2378.jpg)

**3. urban/1947**

![urban/1947](K2b-e80_beats_a7/03_urban_1947.jpg)

**4. rural/2697**

![rural/2697](K2b-e80_beats_a7/04_rural_2697.jpg)

**5. rural/3023**

![rural/3023](K2b-e80_beats_a7/05_rural_3023.jpg)

**6. rural/2639**

![rural/2639](K2b-e80_beats_a7/06_rural_2639.jpg)

## a7_beats_K2b-e80

Largest K=4 lead of a7 over K2b-e80, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1449](a7_beats_K2b-e80/01_urban_1449.jpg) | 52.2 / 51.4 | 0.9 / 25.0 | 2.0 / 0.0 | 0.1 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 2 | [urban/3951](a7_beats_K2b-e80/02_urban_3951.jpg) | 76.8 / 76.7 | 77.6 / 78.2 | 78.3 / 82.4 | 75.3 / 73.8 | 33.3 / 28.0 | 82.2 / 83.3 | 84.1 / 85.4 | 81.7 / 82.7 |
| 3 | [urban/1975](a7_beats_K2b-e80/03_urban_1975.jpg) | 65.9 / 65.6 | 64.9 / 67.2 | 65.5 / 69.4 | 54.9 / 49.0 | 20.1 / 18.1 | 33.2 / 32.4 | 18.6 / 22.9 | 45.2 / 44.5 |
| 4 | [rural/408](a7_beats_K2b-e80/04_rural_408.jpg) | 61.4 / 63.5 | 44.5 / 44.3 | 32.1 / 27.6 | 0.0 / 0.0 | 29.5 / 28.2 | 0.0 / 0.0 | 18.4 / 6.9 | 66.1 / 64.7 |
| 5 | [urban/2202](a7_beats_K2b-e80/05_urban_2202.jpg) | 66.8 / 66.8 | 63.6 / 61.0 | 72.2 / 73.9 | 56.7 / 53.8 | 35.6 / 31.5 | 30.1 / 29.6 | 48.1 / 37.2 | 78.7 / 79.2 |
| 6 | [rural/3046](a7_beats_K2b-e80/06_rural_3046.jpg) | 68.3 / 68.5 | 72.1 / 73.4 | 73.4 / 73.9 | 48.5 / 69.4 | 29.3 / 33.4 | 74.2 / 73.5 | 35.1 / 55.4 | 71.6 / 71.5 |

**1. urban/1449**

![urban/1449](a7_beats_K2b-e80/01_urban_1449.jpg)

**2. urban/3951**

![urban/3951](a7_beats_K2b-e80/02_urban_3951.jpg)

**3. urban/1975**

![urban/1975](a7_beats_K2b-e80/03_urban_1975.jpg)

**4. rural/408**

![rural/408](a7_beats_K2b-e80/04_rural_408.jpg)

**5. urban/2202**

![urban/2202](a7_beats_K2b-e80/05_urban_2202.jpg)

**6. rural/3046**

![rural/3046](a7_beats_K2b-e80/06_rural_3046.jpg)

## T2-e80-ema_late

Largest K=1 -> K=4 gain of T2-e80-ema (where its steps 2-4 matter most).

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/275](T2-e80-ema_late/01_rural_275.jpg) | 43.2 / 40.3 | 52.1 / 43.2 | 49.6 / 48.9 | 41.4 / 42.3 | 42.6 / 44.8 | 27.2 / 42.8 | 38.3 / 39.4 | 41.5 / 43.0 |
| 2 | [urban/1771](T2-e80-ema_late/02_urban_1771.jpg) | 28.0 / 26.0 | 48.1 / 45.1 | 24.3 / 26.9 | 25.9 / 26.7 | 17.2 / 23.6 | 46.6 / 57.6 | 31.7 / 38.6 | 30.3 / 29.6 |
| 3 | [urban/2187](T2-e80-ema_late/03_urban_2187.jpg) | 30.6 / 30.9 | 34.4 / 33.1 | 35.9 / 37.8 | 33.1 / 32.2 | 41.7 / 43.2 | 40.6 / 51.3 | 27.4 / 27.8 | 40.3 / 41.9 |
| 4 | [urban/3544](T2-e80-ema_late/04_urban_3544.jpg) | 39.1 / 39.2 | 58.5 / 59.4 | 26.6 / 28.1 | 25.4 / 30.3 | 48.1 / 53.1 | 54.4 / 63.9 | 53.5 / 56.6 | 50.6 / 59.0 |
| 5 | [rural/1190](T2-e80-ema_late/05_rural_1190.jpg) | 50.6 / 50.1 | 60.8 / 62.6 | 56.3 / 59.2 | 55.5 / 60.4 | 61.4 / 63.2 | 60.3 / 69.4 | 61.7 / 66.6 | 62.7 / 67.5 |
| 6 | [urban/3892](T2-e80-ema_late/06_urban_3892.jpg) | 41.2 / 42.7 | 46.2 / 46.8 | 46.9 / 48.9 | 43.4 / 46.6 | 48.9 / 51.0 | 49.4 / 58.4 | 52.1 / 60.5 | 48.5 / 52.9 |

**1. rural/275**

![rural/275](T2-e80-ema_late/01_rural_275.jpg)

**2. urban/1771**

![urban/1771](T2-e80-ema_late/02_urban_1771.jpg)

**3. urban/2187**

![urban/2187](T2-e80-ema_late/03_urban_2187.jpg)

**4. urban/3544**

![urban/3544](T2-e80-ema_late/04_urban_3544.jpg)

**5. rural/1190**

![rural/1190](T2-e80-ema_late/05_rural_1190.jpg)

**6. urban/3892**

![urban/3892](T2-e80-ema_late/06_urban_3892.jpg)

## T2-e80-ema_beats_a7

Largest K=4 lead of T2-e80-ema over a7, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2708](T2-e80-ema_beats_a7/01_rural_2708.jpg) | 0.0 / 0.0 | 0.0 / 0.0 | 21.9 / 28.1 | 47.4 / 54.9 | 61.9 / 70.0 | 53.5 / 60.2 | 52.5 / 80.5 | 16.2 / 17.4 |
| 2 | [urban/2378](T2-e80-ema_beats_a7/02_urban_2378.jpg) | 0.0 / 0.0 | 45.8 / 59.7 | 61.5 / 62.1 | 58.0 / 55.4 | 61.6 / 68.8 | 57.2 / 59.4 | 56.0 / 57.1 | 60.9 / 62.8 |
| 3 | [rural/81](T2-e80-ema_beats_a7/03_rural_81.jpg) | 28.7 / 30.4 | 28.6 / 29.0 | 33.0 / 33.9 | 77.8 / 80.2 | 41.7 / 51.0 | 81.5 / 83.3 | 82.7 / 83.9 | 82.7 / 83.4 |
| 4 | [rural/2639](T2-e80-ema_beats_a7/04_rural_2639.jpg) | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 14.7 / 37.8 | 42.5 / 45.9 | 0.0 / 0.0 | 0.0 / 0.0 |
| 5 | [rural/2697](T2-e80-ema_beats_a7/05_rural_2697.jpg) | 48.7 / 37.6 | 77.0 / 76.0 | 80.0 / 79.0 | 66.7 / 69.1 | 79.0 / 79.2 | 79.8 / 79.9 | 80.1 / 80.7 | 81.3 / 84.6 |
| 6 | [urban/1572](T2-e80-ema_beats_a7/06_urban_1572.jpg) | 39.6 / 36.4 | 63.9 / 47.1 | 6.4 / 1.2 | 62.8 / 58.5 | 60.5 / 57.6 | 76.2 / 74.8 | 69.8 / 71.1 | 60.0 / 29.8 |

**1. rural/2708**

![rural/2708](T2-e80-ema_beats_a7/01_rural_2708.jpg)

**2. urban/2378**

![urban/2378](T2-e80-ema_beats_a7/02_urban_2378.jpg)

**3. rural/81**

![rural/81](T2-e80-ema_beats_a7/03_rural_81.jpg)

**4. rural/2639**

![rural/2639](T2-e80-ema_beats_a7/04_rural_2639.jpg)

**5. rural/2697**

![rural/2697](T2-e80-ema_beats_a7/05_rural_2697.jpg)

**6. urban/1572**

![urban/1572](T2-e80-ema_beats_a7/06_urban_1572.jpg)

## a7_beats_T2-e80-ema

Largest K=4 lead of a7 over T2-e80-ema, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/408](a7_beats_T2-e80-ema/01_rural_408.jpg) | 61.4 / 63.5 | 44.5 / 44.3 | 32.1 / 27.6 | 0.0 / 0.0 | 29.5 / 28.2 | 0.0 / 0.0 | 18.4 / 6.9 | 66.1 / 64.7 |
| 2 | [urban/1449](a7_beats_T2-e80-ema/02_urban_1449.jpg) | 52.2 / 51.4 | 0.9 / 25.0 | 2.0 / 0.0 | 0.1 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 3 | [rural/2996](a7_beats_T2-e80-ema/03_rural_2996.jpg) | 48.0 / 47.2 | 45.1 / 46.4 | 51.7 / 67.1 | 23.8 / 20.3 | 22.4 / 24.4 | 4.6 / 0.0 | 24.3 / 22.1 | 18.8 / 27.0 |
| 4 | [urban/3878](a7_beats_T2-e80-ema/04_urban_3878.jpg) | 45.8 / 46.9 | 44.5 / 49.0 | 20.4 / 22.7 | 6.8 / 4.8 | 14.6 / 14.3 | 0.0 / 0.1 | 0.0 / 0.0 | 20.9 / 25.5 |
| 5 | [rural/3306](a7_beats_T2-e80-ema/05_rural_3306.jpg) | 54.9 / 53.7 | 23.0 / 18.1 | 32.9 / 39.9 | 14.8 / 14.7 | 47.4 / 53.2 | 9.5 / 10.6 | 53.3 / 59.1 | 9.9 / 10.4 |
| 6 | [urban/2202](a7_beats_T2-e80-ema/06_urban_2202.jpg) | 66.8 / 66.8 | 63.6 / 61.0 | 72.2 / 73.9 | 56.7 / 53.8 | 35.6 / 31.5 | 30.1 / 29.6 | 48.1 / 37.2 | 78.7 / 79.2 |

**1. rural/408**

![rural/408](a7_beats_T2-e80-ema/01_rural_408.jpg)

**2. urban/1449**

![urban/1449](a7_beats_T2-e80-ema/02_urban_1449.jpg)

**3. rural/2996**

![rural/2996](a7_beats_T2-e80-ema/03_rural_2996.jpg)

**4. urban/3878**

![urban/3878](a7_beats_T2-e80-ema/04_urban_3878.jpg)

**5. rural/3306**

![rural/3306](a7_beats_T2-e80-ema/05_rural_3306.jpg)

**6. urban/2202**

![urban/2202](a7_beats_T2-e80-ema/06_urban_2202.jpg)

## imglr3-e80-ema_late

Largest K=1 -> K=4 gain of imglr3-e80-ema (where its steps 2-4 matter most).

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2708](imglr3-e80-ema_late/01_rural_2708.jpg) | 0.0 / 0.0 | 0.0 / 0.0 | 21.9 / 28.1 | 47.4 / 54.9 | 61.9 / 70.0 | 53.5 / 60.2 | 52.5 / 80.5 | 16.2 / 17.4 |
| 2 | [rural/3046](imglr3-e80-ema_late/02_rural_3046.jpg) | 68.3 / 68.5 | 72.1 / 73.4 | 73.4 / 73.9 | 48.5 / 69.4 | 29.3 / 33.4 | 74.2 / 73.5 | 35.1 / 55.4 | 71.6 / 71.5 |
| 3 | [rural/2614](imglr3-e80-ema_late/03_rural_2614.jpg) | 9.6 / 6.5 | 0.0 / 0.0 | 9.8 / 19.3 | 0.0 / 0.0 | 2.1 / 10.0 | 6.0 / 6.8 | 9.7 / 20.9 | 0.0 / 0.0 |
| 4 | [rural/3298](imglr3-e80-ema_late/04_rural_3298.jpg) | 59.8 / 58.6 | 62.3 / 62.0 | 51.5 / 50.7 | 47.2 / 49.2 | 61.6 / 65.4 | 57.7 / 63.0 | 56.1 / 66.0 | 62.6 / 66.5 |
| 5 | [rural/2830](imglr3-e80-ema_late/05_rural_2830.jpg) | 43.0 / 42.6 | 28.1 / 27.9 | 10.8 / 12.1 | 35.1 / 31.5 | 0.4 / 12.7 | 33.1 / 34.3 | 16.9 / 26.7 | 30.3 / 30.2 |
| 6 | [urban/1595](imglr3-e80-ema_late/06_urban_1595.jpg) | 51.2 / 51.2 | 48.8 / 48.4 | 53.6 / 56.5 | 52.2 / 54.1 | 44.1 / 45.0 | 57.0 / 59.8 | 36.4 / 45.5 | 46.8 / 49.6 |

**1. rural/2708**

![rural/2708](imglr3-e80-ema_late/01_rural_2708.jpg)

**2. rural/3046**

![rural/3046](imglr3-e80-ema_late/02_rural_3046.jpg)

**3. rural/2614**

![rural/2614](imglr3-e80-ema_late/03_rural_2614.jpg)

**4. rural/3298**

![rural/3298](imglr3-e80-ema_late/04_rural_3298.jpg)

**5. rural/2830**

![rural/2830](imglr3-e80-ema_late/05_rural_2830.jpg)

**6. urban/1595**

![urban/1595](imglr3-e80-ema_late/06_urban_1595.jpg)

## imglr3-e80-ema_beats_a7

Largest K=4 lead of imglr3-e80-ema over a7, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2708](imglr3-e80-ema_beats_a7/01_rural_2708.jpg) | 0.0 / 0.0 | 0.0 / 0.0 | 21.9 / 28.1 | 47.4 / 54.9 | 61.9 / 70.0 | 53.5 / 60.2 | 52.5 / 80.5 | 16.2 / 17.4 |
| 2 | [urban/2378](imglr3-e80-ema_beats_a7/02_urban_2378.jpg) | 0.0 / 0.0 | 45.8 / 59.7 | 61.5 / 62.1 | 58.0 / 55.4 | 61.6 / 68.8 | 57.2 / 59.4 | 56.0 / 57.1 | 60.9 / 62.8 |
| 3 | [rural/81](imglr3-e80-ema_beats_a7/03_rural_81.jpg) | 28.7 / 30.4 | 28.6 / 29.0 | 33.0 / 33.9 | 77.8 / 80.2 | 41.7 / 51.0 | 81.5 / 83.3 | 82.7 / 83.9 | 82.7 / 83.4 |
| 4 | [urban/1747](imglr3-e80-ema_beats_a7/04_urban_1747.jpg) | 29.8 / 28.8 | 39.9 / 39.9 | 26.7 / 21.9 | 50.6 / 36.8 | 54.7 / 56.9 | 73.6 / 66.5 | 79.1 / 76.4 | 65.7 / 67.0 |
| 5 | [rural/2697](imglr3-e80-ema_beats_a7/05_rural_2697.jpg) | 48.7 / 37.6 | 77.0 / 76.0 | 80.0 / 79.0 | 66.7 / 69.1 | 79.0 / 79.2 | 79.8 / 79.9 | 80.1 / 80.7 | 81.3 / 84.6 |
| 6 | [urban/1669](imglr3-e80-ema_beats_a7/06_urban_1669.jpg) | 1.0 / 0.6 | 32.3 / 38.0 | 35.6 / 35.4 | 40.0 / 42.5 | 29.1 / 30.8 | 31.6 / 29.0 | 42.4 / 40.2 | 24.8 / 21.3 |

**1. rural/2708**

![rural/2708](imglr3-e80-ema_beats_a7/01_rural_2708.jpg)

**2. urban/2378**

![urban/2378](imglr3-e80-ema_beats_a7/02_urban_2378.jpg)

**3. rural/81**

![rural/81](imglr3-e80-ema_beats_a7/03_rural_81.jpg)

**4. urban/1747**

![urban/1747](imglr3-e80-ema_beats_a7/04_urban_1747.jpg)

**5. rural/2697**

![rural/2697](imglr3-e80-ema_beats_a7/05_rural_2697.jpg)

**6. urban/1669**

![urban/1669](imglr3-e80-ema_beats_a7/06_urban_1669.jpg)

## a7_beats_imglr3-e80-ema

Largest K=4 lead of a7 over imglr3-e80-ema, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/408](a7_beats_imglr3-e80-ema/01_rural_408.jpg) | 61.4 / 63.5 | 44.5 / 44.3 | 32.1 / 27.6 | 0.0 / 0.0 | 29.5 / 28.2 | 0.0 / 0.0 | 18.4 / 6.9 | 66.1 / 64.7 |
| 2 | [urban/1449](a7_beats_imglr3-e80-ema/02_urban_1449.jpg) | 52.2 / 51.4 | 0.9 / 25.0 | 2.0 / 0.0 | 0.1 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 3 | [urban/3878](a7_beats_imglr3-e80-ema/03_urban_3878.jpg) | 45.8 / 46.9 | 44.5 / 49.0 | 20.4 / 22.7 | 6.8 / 4.8 | 14.6 / 14.3 | 0.0 / 0.1 | 0.0 / 0.0 | 20.9 / 25.5 |
| 4 | [urban/1975](a7_beats_imglr3-e80-ema/04_urban_1975.jpg) | 65.9 / 65.6 | 64.9 / 67.2 | 65.5 / 69.4 | 54.9 / 49.0 | 20.1 / 18.1 | 33.2 / 32.4 | 18.6 / 22.9 | 45.2 / 44.5 |
| 5 | [urban/1413](a7_beats_imglr3-e80-ema/05_urban_1413.jpg) | 38.4 / 38.3 | 46.4 / 46.0 | 31.5 / 37.6 | 49.1 / 51.3 | 51.5 / 53.2 | 31.6 / 40.4 | 0.3 / 0.0 | 47.6 / 49.0 |
| 6 | [urban/1464](a7_beats_imglr3-e80-ema/06_urban_1464.jpg) | 30.7 / 32.9 | 9.5 / 17.7 | 0.0 / 0.0 | 3.5 / 0.0 | 39.2 / 49.9 | 0.0 / 0.0 | 0.0 / 0.0 | 24.5 / 33.6 |

**1. rural/408**

![rural/408](a7_beats_imglr3-e80-ema/01_rural_408.jpg)

**2. urban/1449**

![urban/1449](a7_beats_imglr3-e80-ema/02_urban_1449.jpg)

**3. urban/3878**

![urban/3878](a7_beats_imglr3-e80-ema/03_urban_3878.jpg)

**4. urban/1975**

![urban/1975](a7_beats_imglr3-e80-ema/04_urban_1975.jpg)

**5. urban/1413**

![urban/1413](a7_beats_imglr3-e80-ema/05_urban_1413.jpg)

**6. urban/1464**

![urban/1464](a7_beats_imglr3-e80-ema/06_urban_1464.jpg)

## spade-t2lr3-ema_late

Largest K=1 -> K=4 gain of spade-t2lr3-ema (where its steps 2-4 matter most).

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/540](spade-t2lr3-ema_late/01_rural_540.jpg) | 48.1 / 49.0 | 55.2 / 56.0 | 53.1 / 55.4 | 44.6 / 44.1 | 57.3 / 61.6 | 62.6 / 67.2 | 61.3 / 67.4 | 51.9 / 66.1 |
| 2 | [rural/741](spade-t2lr3-ema_late/02_rural_741.jpg) | 38.2 / 38.4 | 37.7 / 38.1 | 37.6 / 39.6 | 34.4 / 36.5 | 37.6 / 39.3 | 37.5 / 41.0 | 38.4 / 40.7 | 41.1 / 52.0 |
| 3 | [rural/1248](spade-t2lr3-ema_late/03_rural_1248.jpg) | 28.4 / 28.5 | 29.5 / 30.4 | 29.4 / 28.9 | 31.5 / 37.4 | 36.6 / 35.2 | 26.6 / 31.5 | 43.6 / 52.2 | 38.2 / 49.0 |
| 4 | [rural/887](spade-t2lr3-ema_late/04_rural_887.jpg) | 58.0 / 58.4 | 60.6 / 63.7 | 54.4 / 57.5 | 45.0 / 45.8 | 56.8 / 58.8 | 47.9 / 51.6 | 57.5 / 55.2 | 6.0 / 16.7 |
| 5 | [urban/3607](spade-t2lr3-ema_late/05_urban_3607.jpg) | 54.0 / 53.4 | 56.4 / 56.2 | 52.4 / 52.3 | 62.8 / 65.1 | 35.0 / 41.9 | 48.5 / 49.7 | 54.7 / 57.1 | 35.4 / 46.0 |
| 6 | [urban/3660](spade-t2lr3-ema_late/06_urban_3660.jpg) | 48.2 / 46.8 | 39.5 / 37.5 | 41.7 / 41.4 | 41.2 / 40.0 | 43.1 / 44.2 | 56.6 / 56.0 | 34.2 / 34.3 | 55.9 / 65.8 |

**1. rural/540**

![rural/540](spade-t2lr3-ema_late/01_rural_540.jpg)

**2. rural/741**

![rural/741](spade-t2lr3-ema_late/02_rural_741.jpg)

**3. rural/1248**

![rural/1248](spade-t2lr3-ema_late/03_rural_1248.jpg)

**4. rural/887**

![rural/887](spade-t2lr3-ema_late/04_rural_887.jpg)

**5. urban/3607**

![urban/3607](spade-t2lr3-ema_late/05_urban_3607.jpg)

**6. urban/3660**

![urban/3660](spade-t2lr3-ema_late/06_urban_3660.jpg)

## spade-t2lr3-ema_beats_a7

Largest K=4 lead of spade-t2lr3-ema over a7, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2378](spade-t2lr3-ema_beats_a7/01_urban_2378.jpg) | 0.0 / 0.0 | 45.8 / 59.7 | 61.5 / 62.1 | 58.0 / 55.4 | 61.6 / 68.8 | 57.2 / 59.4 | 56.0 / 57.1 | 60.9 / 62.8 |
| 2 | [rural/81](spade-t2lr3-ema_beats_a7/02_rural_81.jpg) | 28.7 / 30.4 | 28.6 / 29.0 | 33.0 / 33.9 | 77.8 / 80.2 | 41.7 / 51.0 | 81.5 / 83.3 | 82.7 / 83.9 | 82.7 / 83.4 |
| 3 | [rural/3023](spade-t2lr3-ema_beats_a7/03_rural_3023.jpg) | 9.5 / 12.4 | 43.8 / 44.3 | 38.4 / 45.2 | 38.8 / 44.5 | 57.4 / 50.8 | 46.2 / 48.9 | 40.1 / 41.9 | 59.3 / 63.0 |
| 4 | [rural/2697](spade-t2lr3-ema_beats_a7/04_rural_2697.jpg) | 48.7 / 37.6 | 77.0 / 76.0 | 80.0 / 79.0 | 66.7 / 69.1 | 79.0 / 79.2 | 79.8 / 79.9 | 80.1 / 80.7 | 81.3 / 84.6 |
| 5 | [urban/1747](spade-t2lr3-ema_beats_a7/05_urban_1747.jpg) | 29.8 / 28.8 | 39.9 / 39.9 | 26.7 / 21.9 | 50.6 / 36.8 | 54.7 / 56.9 | 73.6 / 66.5 | 79.1 / 76.4 | 65.7 / 67.0 |
| 6 | [rural/3119](spade-t2lr3-ema_beats_a7/06_rural_3119.jpg) | 0.8 / 0.8 | 19.1 / 19.6 | 19.6 / 21.6 | 24.3 / 29.5 | 28.7 / 30.3 | 25.5 / 26.2 | 32.8 / 33.7 | 25.4 / 30.7 |

**1. urban/2378**

![urban/2378](spade-t2lr3-ema_beats_a7/01_urban_2378.jpg)

**2. rural/81**

![rural/81](spade-t2lr3-ema_beats_a7/02_rural_81.jpg)

**3. rural/3023**

![rural/3023](spade-t2lr3-ema_beats_a7/03_rural_3023.jpg)

**4. rural/2697**

![rural/2697](spade-t2lr3-ema_beats_a7/04_rural_2697.jpg)

**5. urban/1747**

![urban/1747](spade-t2lr3-ema_beats_a7/05_urban_1747.jpg)

**6. rural/3119**

![rural/3119](spade-t2lr3-ema_beats_a7/06_rural_3119.jpg)

## a7_beats_spade-t2lr3-ema

Largest K=4 lead of a7 over spade-t2lr3-ema, per image.

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1449](a7_beats_spade-t2lr3-ema/01_urban_1449.jpg) | 52.2 / 51.4 | 0.9 / 25.0 | 2.0 / 0.0 | 0.1 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 2 | [rural/3306](a7_beats_spade-t2lr3-ema/02_rural_3306.jpg) | 54.9 / 53.7 | 23.0 / 18.1 | 32.9 / 39.9 | 14.8 / 14.7 | 47.4 / 53.2 | 9.5 / 10.6 | 53.3 / 59.1 | 9.9 / 10.4 |
| 3 | [rural/887](a7_beats_spade-t2lr3-ema/03_rural_887.jpg) | 58.0 / 58.4 | 60.6 / 63.7 | 54.4 / 57.5 | 45.0 / 45.8 | 56.8 / 58.8 | 47.9 / 51.6 | 57.5 / 55.2 | 6.0 / 16.7 |
| 4 | [urban/3934](a7_beats_spade-t2lr3-ema/04_urban_3934.jpg) | 27.9 / 27.8 | 31.2 / 37.6 | 32.5 / 29.6 | 29.5 / 29.0 | 33.7 / 31.2 | 24.8 / 33.2 | 24.2 / 24.3 | 1.1 / 3.3 |
| 5 | [urban/3878](a7_beats_spade-t2lr3-ema/05_urban_3878.jpg) | 45.8 / 46.9 | 44.5 / 49.0 | 20.4 / 22.7 | 6.8 / 4.8 | 14.6 / 14.3 | 0.0 / 0.1 | 0.0 / 0.0 | 20.9 / 25.5 |
| 6 | [urban/1975](a7_beats_spade-t2lr3-ema/06_urban_1975.jpg) | 65.9 / 65.6 | 64.9 / 67.2 | 65.5 / 69.4 | 54.9 / 49.0 | 20.1 / 18.1 | 33.2 / 32.4 | 18.6 / 22.9 | 45.2 / 44.5 |

**1. urban/1449**

![urban/1449](a7_beats_spade-t2lr3-ema/01_urban_1449.jpg)

**2. rural/3306**

![rural/3306](a7_beats_spade-t2lr3-ema/02_rural_3306.jpg)

**3. rural/887**

![rural/887](a7_beats_spade-t2lr3-ema/03_rural_887.jpg)

**4. urban/3934**

![urban/3934](a7_beats_spade-t2lr3-ema/04_urban_3934.jpg)

**5. urban/3878**

![urban/3878](a7_beats_spade-t2lr3-ema/05_urban_3878.jpg)

**6. urban/1975**

![urban/1975](a7_beats_spade-t2lr3-ema/06_urban_1975.jpg)

## a7_late

Largest K=1 -> K=4 gain of a7 (where its steps 2-4 matter most).

| # | Image | a7 K1 / K4 | a10 K1 / K4 | B0 K1 / K4 | K2b K1 / K4 | K2b-e80 K1 / K4 | T2-e80-ema K1 / K4 | imglr3-e80-ema K1 / K4 | spade-t2lr3-ema K1 / K4 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2887](a7_late/01_rural_2887.jpg) | 44.4 / 50.9 | 61.6 / 63.3 | 58.3 / 58.8 | 25.3 / 24.2 | 64.4 / 68.4 | 70.0 / 70.8 | 28.9 / 28.0 | 44.9 / 50.4 |
| 2 | [rural/1349](a7_late/02_rural_1349.jpg) | 21.6 / 27.4 | 54.8 / 52.6 | 67.5 / 62.9 | 70.4 / 71.4 | 58.8 / 56.1 | 59.8 / 54.7 | 58.9 / 54.6 | 58.4 / 55.8 |
| 3 | [rural/3446](a7_late/03_rural_3446.jpg) | 17.5 / 20.6 | 32.8 / 31.4 | 27.4 / 27.7 | 26.6 / 26.6 | 29.8 / 31.5 | 32.8 / 30.9 | 33.6 / 31.9 | 27.9 / 27.7 |
| 4 | [rural/2978](a7_late/04_rural_2978.jpg) | 29.4 / 32.4 | 32.8 / 33.9 | 32.2 / 31.1 | 28.5 / 26.2 | 34.8 / 36.7 | 31.3 / 28.2 | 26.2 / 22.9 | 22.2 / 17.4 |
| 5 | [rural/3023](a7_late/05_rural_3023.jpg) | 9.5 / 12.4 | 43.8 / 44.3 | 38.4 / 45.2 | 38.8 / 44.5 | 57.4 / 50.8 | 46.2 / 48.9 | 40.1 / 41.9 | 59.3 / 63.0 |
| 6 | [urban/1464](a7_late/06_urban_1464.jpg) | 30.7 / 32.9 | 9.5 / 17.7 | 0.0 / 0.0 | 3.5 / 0.0 | 39.2 / 49.9 | 0.0 / 0.0 | 0.0 / 0.0 | 24.5 / 33.6 |

**1. rural/2887**

![rural/2887](a7_late/01_rural_2887.jpg)

**2. rural/1349**

![rural/1349](a7_late/02_rural_1349.jpg)

**3. rural/3446**

![rural/3446](a7_late/03_rural_3446.jpg)

**4. rural/2978**

![rural/2978](a7_late/04_rural_2978.jpg)

**5. rural/3023**

![rural/3023](a7_late/05_rural_3023.jpg)

**6. urban/1464**

![urban/1464](a7_late/06_urban_1464.jpg)
