# Same images, 3 runs: T2-e80 vs K2b-e80 vs unetmid-e80 (seed 0, refiner_best)

Made by `project_a/cli/diag/compare_runs.py` from each run's `examples/scores.csv` (per-image quality at K=0/1/2/4, 839 fold-0 images). Statistics use the 527 images with at least 1% road. Per-image means, so they differ from the pixel-pooled fold metric.

| Name | Run (weights) |
|---|---|
| T2 | `fdzeolla-attempt11-k2b-t2-e80/refiner_best` |
| K2b80 | `fdzeolla-attempt11-k2b-e80/refiner_best` |
| unetmid | `fdzeolla-attempt11-k2b-unetmid-e80/refiner_best` |

## Numbers

| Run | K=0 | K=1 | K=2 | K=4 | K1->K2 | K2->K4 | IoU K4 | clDice K4 | BIoU K4 |
|---|---|---|---|---|---|---|---|---|---|
| T2 | 52.43 | 58.64 | 59.27 | 59.44 | +0.63 | +0.17 | 64.81 | 78.08 | 18.07 |
| K2b80 | 52.43 | 58.40 | 59.09 | 59.14 | +0.69 | +0.05 | 64.40 | 78.01 | 17.68 |
| unetmid | 52.43 | 58.17 | 58.94 | 59.22 | +0.77 | +0.27 | 64.19 | 78.04 | 18.54 |

Against the base (T2), per image at K=4. 'At K1 already' = of those images, how many already had the same sign of difference at K=1 (a lead from step 1, not from steps 2-4).

| Run | Mean K4 diff | Urban | Rural | Wins > 1 (at K1 already) | Losses > 1 (at K1 already) |
|---|---|---|---|---|---|
| K2b80 | -0.30 | -1.09 | +0.82 | 184 (161) | 211 (188) |
| unetmid | -0.22 | -0.78 | +0.57 | 213 (184) | 179 (163) |

Panels: top row = image, truth, H0 (K=0) errors, H0 probability; one row per run = K=1, K=2, K=4 errors and the K=4 road probability. White = hit, red = false road, blue = missed, gray = no-data.

Categories: [K2b80_late](#k2b80_late), [K2b80_beats_T2](#k2b80_beats_t2), [T2_beats_K2b80](#t2_beats_k2b80), [unetmid_late](#unetmid_late), [unetmid_beats_T2](#unetmid_beats_t2), [T2_beats_unetmid](#t2_beats_unetmid), [T2_late](#t2_late)

## K2b80_late

Largest K=1 -> K=4 gain of K2b80 (where its steps 2-4 matter most).

| # | Image | T2 K1 / K4 | K2b80 K1 / K4 | unetmid K1 / K4 |
|---|---|---|---|---|
| 1 | [rural/2639](K2b80_late/01_rural_2639.jpg) | 4.0 / 0.0 | 14.7 / 37.8 | 39.8 / 45.3 |
| 2 | [rural/1322](K2b80_late/02_rural_1322.jpg) | 66.5 / 74.6 | 39.1 / 57.1 | 33.2 / 34.4 |
| 3 | [rural/2830](K2b80_late/03_rural_2830.jpg) | 31.3 / 33.6 | 0.4 / 12.7 | 21.8 / 38.7 |
| 4 | [urban/1464](K2b80_late/04_urban_1464.jpg) | 0.0 / 0.0 | 39.2 / 49.9 | 0.0 / 0.0 |
| 5 | [rural/925](K2b80_late/05_rural_925.jpg) | 59.0 / 58.6 | 63.4 / 72.8 | 65.0 / 71.4 |
| 6 | [rural/81](K2b80_late/06_rural_81.jpg) | 83.6 / 83.1 | 41.7 / 51.0 | 83.9 / 83.9 |

**1. rural/2639**

![rural/2639](K2b80_late/01_rural_2639.jpg)

**2. rural/1322**

![rural/1322](K2b80_late/02_rural_1322.jpg)

**3. rural/2830**

![rural/2830](K2b80_late/03_rural_2830.jpg)

**4. urban/1464**

![urban/1464](K2b80_late/04_urban_1464.jpg)

**5. rural/925**

![rural/925](K2b80_late/05_rural_925.jpg)

**6. rural/81**

![rural/81](K2b80_late/06_rural_81.jpg)

## K2b80_beats_T2

Largest K=4 lead of K2b80 over T2, per image.

| # | Image | T2 K1 / K4 | K2b80 K1 / K4 | unetmid K1 / K4 |
|---|---|---|---|---|
| 1 | [urban/1947](K2b80_beats_T2/01_urban_1947.jpg) | 0.0 / 0.0 | 64.4 / 61.0 | 0.0 / 0.0 |
| 2 | [urban/1464](K2b80_beats_T2/02_urban_1464.jpg) | 0.0 / 0.0 | 39.2 / 49.9 | 0.0 / 0.0 |
| 3 | [rural/3306](K2b80_beats_T2/03_rural_3306.jpg) | 11.1 / 10.7 | 47.4 / 53.2 | 54.6 / 55.6 |
| 4 | [rural/2639](K2b80_beats_T2/04_rural_2639.jpg) | 4.0 / 0.0 | 14.7 / 37.8 | 39.8 / 45.3 |
| 5 | [rural/408](K2b80_beats_T2/05_rural_408.jpg) | 0.0 / 0.0 | 29.5 / 28.2 | 57.1 / 60.3 |
| 6 | [urban/1413](K2b80_beats_T2/06_urban_1413.jpg) | 24.1 / 27.4 | 51.5 / 53.2 | 0.0 / 0.0 |

**1. urban/1947**

![urban/1947](K2b80_beats_T2/01_urban_1947.jpg)

**2. urban/1464**

![urban/1464](K2b80_beats_T2/02_urban_1464.jpg)

**3. rural/3306**

![rural/3306](K2b80_beats_T2/03_rural_3306.jpg)

**4. rural/2639**

![rural/2639](K2b80_beats_T2/04_rural_2639.jpg)

**5. rural/408**

![rural/408](K2b80_beats_T2/05_rural_408.jpg)

**6. urban/1413**

![urban/1413](K2b80_beats_T2/06_urban_1413.jpg)

## T2_beats_K2b80

Largest K=4 lead of T2 over K2b80, per image.

| # | Image | T2 K1 / K4 | K2b80 K1 / K4 | unetmid K1 / K4 |
|---|---|---|---|---|
| 1 | [urban/3951](T2_beats_K2b80/01_urban_3951.jpg) | 81.7 / 83.0 | 33.3 / 28.0 | 85.7 / 85.7 |
| 2 | [rural/3046](T2_beats_K2b80/02_rural_3046.jpg) | 73.9 / 73.6 | 29.3 / 33.4 | 48.8 / 54.4 |
| 3 | [urban/1771](T2_beats_K2b80/03_urban_1771.jpg) | 46.9 / 59.0 | 17.2 / 23.6 | 39.5 / 59.5 |
| 4 | [rural/81](T2_beats_K2b80/04_rural_81.jpg) | 83.6 / 83.1 | 41.7 / 51.0 | 83.9 / 83.9 |
| 5 | [urban/4165](T2_beats_K2b80/05_urban_4165.jpg) | 79.6 / 83.0 | 61.1 / 56.8 | 85.0 / 85.9 |
| 6 | [urban/3927](T2_beats_K2b80/06_urban_3927.jpg) | 63.5 / 64.8 | 41.4 / 40.4 | 62.1 / 72.9 |

**1. urban/3951**

![urban/3951](T2_beats_K2b80/01_urban_3951.jpg)

**2. rural/3046**

![rural/3046](T2_beats_K2b80/02_rural_3046.jpg)

**3. urban/1771**

![urban/1771](T2_beats_K2b80/03_urban_1771.jpg)

**4. rural/81**

![rural/81](T2_beats_K2b80/04_rural_81.jpg)

**5. urban/4165**

![urban/4165](T2_beats_K2b80/05_urban_4165.jpg)

**6. urban/3927**

![urban/3927](T2_beats_K2b80/06_urban_3927.jpg)

## unetmid_late

Largest K=1 -> K=4 gain of unetmid (where its steps 2-4 matter most).

| # | Image | T2 K1 / K4 | K2b80 K1 / K4 | unetmid K1 / K4 |
|---|---|---|---|---|
| 1 | [urban/1771](unetmid_late/01_urban_1771.jpg) | 46.9 / 59.0 | 17.2 / 23.6 | 39.5 / 59.5 |
| 2 | [rural/2830](unetmid_late/02_rural_2830.jpg) | 31.3 / 33.6 | 0.4 / 12.7 | 21.8 / 38.7 |
| 3 | [urban/3778](unetmid_late/03_urban_3778.jpg) | 63.0 / 67.0 | 65.5 / 68.0 | 52.0 / 65.8 |
| 4 | [urban/2202](unetmid_late/04_urban_2202.jpg) | 33.6 / 31.4 | 35.6 / 31.5 | 57.0 / 69.1 |
| 5 | [urban/3927](unetmid_late/05_urban_3927.jpg) | 63.5 / 64.8 | 41.4 / 40.4 | 62.1 / 72.9 |
| 6 | [urban/1734](unetmid_late/06_urban_1734.jpg) | 21.9 / 18.2 | 24.3 / 23.5 | 24.4 / 34.9 |

**1. urban/1771**

![urban/1771](unetmid_late/01_urban_1771.jpg)

**2. rural/2830**

![rural/2830](unetmid_late/02_rural_2830.jpg)

**3. urban/3778**

![urban/3778](unetmid_late/03_urban_3778.jpg)

**4. urban/2202**

![urban/2202](unetmid_late/04_urban_2202.jpg)

**5. urban/3927**

![urban/3927](unetmid_late/05_urban_3927.jpg)

**6. urban/1734**

![urban/1734](unetmid_late/06_urban_1734.jpg)

## unetmid_beats_T2

Largest K=4 lead of unetmid over T2, per image.

| # | Image | T2 K1 / K4 | K2b80 K1 / K4 | unetmid K1 / K4 |
|---|---|---|---|---|
| 1 | [rural/408](unetmid_beats_T2/01_rural_408.jpg) | 0.0 / 0.0 | 29.5 / 28.2 | 57.1 / 60.3 |
| 2 | [rural/2639](unetmid_beats_T2/02_rural_2639.jpg) | 4.0 / 0.0 | 14.7 / 37.8 | 39.8 / 45.3 |
| 3 | [rural/3306](unetmid_beats_T2/03_rural_3306.jpg) | 11.1 / 10.7 | 47.4 / 53.2 | 54.6 / 55.6 |
| 4 | [urban/2202](unetmid_beats_T2/04_urban_2202.jpg) | 33.6 / 31.4 | 35.6 / 31.5 | 57.0 / 69.1 |
| 5 | [rural/2996](unetmid_beats_T2/05_rural_2996.jpg) | 2.1 / 0.0 | 22.4 / 24.4 | 27.1 / 32.4 |
| 6 | [urban/1586](unetmid_beats_T2/06_urban_1586.jpg) | 47.3 / 45.5 | 52.8 / 47.5 | 67.1 / 74.8 |

**1. rural/408**

![rural/408](unetmid_beats_T2/01_rural_408.jpg)

**2. rural/2639**

![rural/2639](unetmid_beats_T2/02_rural_2639.jpg)

**3. rural/3306**

![rural/3306](unetmid_beats_T2/03_rural_3306.jpg)

**4. urban/2202**

![urban/2202](unetmid_beats_T2/04_urban_2202.jpg)

**5. rural/2996**

![rural/2996](unetmid_beats_T2/05_rural_2996.jpg)

**6. urban/1586**

![urban/1586](unetmid_beats_T2/06_urban_1586.jpg)

## T2_beats_unetmid

Largest K=4 lead of T2 over unetmid, per image.

| # | Image | T2 K1 / K4 | K2b80 K1 / K4 | unetmid K1 / K4 |
|---|---|---|---|---|
| 1 | [rural/887](T2_beats_unetmid/01_rural_887.jpg) | 48.4 / 53.1 | 56.8 / 58.8 | 0.0 / 0.0 |
| 2 | [urban/3607](T2_beats_unetmid/02_urban_3607.jpg) | 49.0 / 47.8 | 35.0 / 41.9 | 0.0 / 0.0 |
| 3 | [urban/1874](T2_beats_unetmid/03_urban_1874.jpg) | 41.8 / 51.4 | 33.0 / 34.7 | 11.5 / 3.6 |
| 4 | [urban/1564](T2_beats_unetmid/04_urban_1564.jpg) | 51.7 / 57.4 | 48.0 / 49.0 | 33.1 / 17.1 |
| 5 | [urban/3544](T2_beats_unetmid/05_urban_3544.jpg) | 50.0 / 60.3 | 48.1 / 53.1 | 23.1 / 20.1 |
| 6 | [rural/1322](T2_beats_unetmid/06_rural_1322.jpg) | 66.5 / 74.6 | 39.1 / 57.1 | 33.2 / 34.4 |

**1. rural/887**

![rural/887](T2_beats_unetmid/01_rural_887.jpg)

**2. urban/3607**

![urban/3607](T2_beats_unetmid/02_urban_3607.jpg)

**3. urban/1874**

![urban/1874](T2_beats_unetmid/03_urban_1874.jpg)

**4. urban/1564**

![urban/1564](T2_beats_unetmid/04_urban_1564.jpg)

**5. urban/3544**

![urban/3544](T2_beats_unetmid/05_urban_3544.jpg)

**6. rural/1322**

![rural/1322](T2_beats_unetmid/06_rural_1322.jpg)

## T2_late

Largest K=1 -> K=4 gain of T2 (where its steps 2-4 matter most).

| # | Image | T2 K1 / K4 | K2b80 K1 / K4 | unetmid K1 / K4 |
|---|---|---|---|---|
| 1 | [rural/275](T2_late/01_rural_275.jpg) | 26.1 / 39.4 | 42.6 / 44.8 | 45.1 / 48.0 |
| 2 | [urban/2440](T2_late/02_urban_2440.jpg) | 49.1 / 61.8 | 55.4 / 57.0 | 45.5 / 46.1 |
| 3 | [urban/1771](T2_late/03_urban_1771.jpg) | 46.9 / 59.0 | 17.2 / 23.6 | 39.5 / 59.5 |
| 4 | [urban/2187](T2_late/04_urban_2187.jpg) | 40.5 / 52.1 | 41.7 / 43.2 | 31.0 / 29.6 |
| 5 | [urban/1667](T2_late/05_urban_1667.jpg) | 29.7 / 41.2 | 21.3 / 28.3 | 24.0 / 29.3 |
| 6 | [urban/3544](T2_late/06_urban_3544.jpg) | 50.0 / 60.3 | 48.1 / 53.1 | 23.1 / 20.1 |

**1. rural/275**

![rural/275](T2_late/01_rural_275.jpg)

**2. urban/2440**

![urban/2440](T2_late/02_urban_2440.jpg)

**3. urban/1771**

![urban/1771](T2_late/03_urban_1771.jpg)

**4. urban/2187**

![urban/2187](T2_late/04_urban_2187.jpg)

**5. urban/1667**

![urban/1667](T2_late/05_urban_1667.jpg)

**6. urban/3544**

![urban/3544](T2_late/06_urban_3544.jpg)
