# Example panels: K2b-e80 (attempt11-k2b-e80, seed 0), fold 0

Made by `project_a/cli/examples.py --share` (839 validation images scored; the full-size PNGs and scores.csv stay with the run on SCC). Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, per image, in percent.

| Mean of per-image quality | K=0 (H0) | K=1 | K=2 | K=4 | K=4, z reset |
|---|---|---|---|---|---|
| All scored images | 48.2 | 58.0 | 59.2 | 59.2 | 54.5 |

This averages each image's own score, so near-empty images count as much as busy ones. The fold metric in the results docs counts pixels over all images together and is different.

How to read a panel (three rows of four tiles):

- Row 1: image, truth (LoveDA classes, road = yellow), prediction at K=0 and K=1.
- Row 2: prediction at K=2, K=4, K=4 with z reset before every step, and how much the road probability changes when z is reset (black = no change, orange = large).
- Row 3: road probability at K=0, 1, 2, 4 (dark purple = 0, yellow = 1).
- Prediction colors: white = road hit, red = false road, blue = missed road, black = background, gray = no-data.

Categories: [worst](#worst), [best](#best), [improves](#improves), [no_gain](#no_gain), [late](#late), [uses_z](#uses_z)

## Where it helps and where it hurts

Change from H0 (K=0) to K=4, as means of per-image scores. Images with under 1% road are left out of every row but the last; there an empty truth and an empty prediction score 100, so that row mostly measures removed false road. The last column is the share of images that get worse by more than 1 point.

| Group | Images | Quality H0 -> K=4 | IoU | clDice | BIoU | Worse by >1 |
|---|---|---|---|---|---|---|
| Rural | 217 | 50.3 -> 62.3 (**+12.0**) | +12.5 | +9.9 | +13.7 | 6% |
| Urban | 310 | 53.9 -> 57.0 (**+3.0**) | +3.6 | +2.1 | +3.1 | 27% |
| Rural, thin roads (1-3% road) | 126 | 46.2 -> 60.8 (**+14.6**) | +15.6 | +11.4 | +16.7 | 6% |
| Rural, medium roads (3-8% road) | 57 | 52.9 -> 62.2 (**+9.3**) | +9.7 | +7.7 | +10.6 | 11% |
| Rural, dense roads (8-100% road) | 34 | 60.9 -> 67.6 (**+6.8**) | +5.4 | +8.1 | +8.0 | 3% |
| Urban, thin roads (1-3% road) | 46 | 39.4 -> 42.2 (**+2.8**) | +3.1 | +1.3 | +4.3 | 35% |
| Urban, medium roads (3-8% road) | 93 | 48.7 -> 53.4 (**+4.7**) | +5.4 | +4.2 | +3.8 | 31% |
| Urban, dense roads (8-100% road) | 171 | 60.7 -> 62.9 (**+2.2**) | +2.6 | +1.2 | +2.4 | 23% |
| H0 quality 0-20 | 28 | 6.7 -> 23.5 (**+16.8**) | +16.5 | +24.5 | +5.8 | 14% |
| H0 quality 20-40 | 82 | 32.2 -> 45.0 (**+12.7**) | +13.3 | +15.0 | +8.1 | 15% |
| H0 quality 40-60 | 213 | 52.0 -> 58.6 (**+6.6**) | +7.4 | +4.1 | +8.3 | 21% |
| H0 quality 60-100 | 204 | 67.3 -> 70.3 (**+3.1**) | +3.4 | +0.1 | +6.6 | 19% |
| Almost no road (< 1%) | 312 | 41.0 -> 59.2 (**+18.2**) | +18.1 | +18.2 | +18.3 | 8% |

## worst

Lowest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2974](worst/01_rural_2974.jpg) | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 |
| 2 | [urban/1449](worst/02_urban_1449.jpg) | 51.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 |
| 3 | [urban/1610](worst/03_urban_1610.jpg) | 0.4 | 0.0 | 0.0 | 0.0 | 6.8 | 0.0 | 0.0 | 0.0 | 0.8 | 13.1 |
| 4 | [urban/2039](worst/04_urban_2039.jpg) | 13.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3.7 |
| 5 | [urban/2207](worst/05_urban_2207.jpg) | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.0 |
| 6 | [urban/2342](worst/06_urban_2342.jpg) | 5.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.4 |

**1. rural/2974**

![rural/2974](worst/01_rural_2974.jpg)

**2. urban/1449**

![urban/1449](worst/02_urban_1449.jpg)

**3. urban/1610**

![urban/1610](worst/03_urban_1610.jpg)

**4. urban/2039**

![urban/2039](worst/04_urban_2039.jpg)

**5. urban/2207**

![urban/2207](worst/05_urban_2207.jpg)

**6. urban/2342**

![urban/2342](worst/06_urban_2342.jpg)

## best

Highest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/1280](best/01_rural_1280.jpg) | 73.7 | 84.8 | 86.3 | 86.3 | 83.8 | 91.7 | 96.9 | 57.0 | 0.1 | 2.1 |
| 2 | [rural/697](best/02_rural_697.jpg) | 68.3 | 85.4 | 85.4 | 85.3 | 84.4 | 85.7 | 99.2 | 63.8 | 0.1 | 1.4 |
| 3 | [rural/1204](best/03_rural_1204.jpg) | 62.7 | 83.7 | 84.5 | 84.4 | 79.5 | 84.6 | 98.4 | 62.8 | 0.1 | 1.1 |
| 4 | [rural/1250](best/04_rural_1250.jpg) | 70.1 | 82.4 | 83.4 | 83.6 | 81.9 | 91.5 | 97.3 | 43.2 | 0.3 | 8.9 |
| 5 | [urban/3982](best/05_urban_3982.jpg) | 75.3 | 83.9 | 83.5 | 83.5 | 83.2 | 96.1 | 99.8 | 27.5 | 0.2 | 14.5 |
| 6 | [urban/3957](best/06_urban_3957.jpg) | 74.9 | 81.8 | 83.0 | 83.0 | 83.4 | 94.9 | 98.9 | 29.7 | 0.1 | 14.1 |

**1. rural/1280**

![rural/1280](best/01_rural_1280.jpg)

**2. rural/697**

![rural/697](best/02_rural_697.jpg)

**3. rural/1204**

![rural/1204](best/03_rural_1204.jpg)

**4. rural/1250**

![rural/1250](best/04_rural_1250.jpg)

**5. urban/3982**

![urban/3982](best/05_urban_3982.jpg)

**6. urban/3957**

![urban/3957](best/06_urban_3957.jpg)

## improves

Largest gain from K=0 (H0) to K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2708](improves/01_rural_2708.jpg) | 0.0 | 61.9 | 69.5 | 70.0 | 71.1 | 76.7 | 93.5 | 18.3 | 0.1 | 1.4 |
| 2 | [urban/2378](improves/02_urban_2378.jpg) | 1.5 | 61.6 | 68.0 | 68.8 | 60.2 | 75.0 | 96.8 | 11.5 | 0.7 | 4.1 |
| 3 | [rural/3023](improves/03_rural_3023.jpg) | 9.3 | 57.4 | 54.6 | 50.8 | 39.0 | 51.7 | 68.8 | 21.7 | 0.9 | 1.0 |
| 4 | [urban/1947](improves/04_urban_1947.jpg) | 22.0 | 64.4 | 62.3 | 61.0 | 57.2 | 72.6 | 79.8 | 3.7 | 0.3 | 1.6 |
| 5 | [rural/540](improves/05_rural_540.jpg) | 23.5 | 57.3 | 61.2 | 61.6 | 54.8 | 57.1 | 81.1 | 43.7 | 0.4 | 1.7 |
| 6 | [rural/2639](improves/06_rural_2639.jpg) | 0.0 | 14.7 | 37.9 | 37.8 | 22.5 | 36.6 | 51.8 | 19.9 | 0.4 | 1.6 |

**1. rural/2708**

![rural/2708](improves/01_rural_2708.jpg)

**2. urban/2378**

![urban/2378](improves/02_urban_2378.jpg)

**3. rural/3023**

![rural/3023](improves/03_rural_3023.jpg)

**4. urban/1947**

![urban/1947](improves/04_urban_1947.jpg)

**5. rural/540**

![rural/540](improves/05_rural_540.jpg)

**6. rural/2639**

![rural/2639](improves/06_rural_2639.jpg)

## no_gain

Smallest gain from K=0 to K=4 (the refiner makes these worse).

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1449](no_gain/01_urban_1449.jpg) | 51.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 |
| 2 | [urban/3951](no_gain/02_urban_3951.jpg) | 78.2 | 33.3 | 28.1 | 28.0 | 34.5 | 25.1 | 51.5 | 0.0 | 1.1 | 13.3 |
| 3 | [urban/1975](no_gain/03_urban_1975.jpg) | 58.7 | 20.1 | 17.6 | 18.1 | 14.4 | 22.2 | 21.8 | 2.2 | 3.7 | 2.1 |
| 4 | [rural/2996](no_gain/04_rural_2996.jpg) | 58.7 | 22.4 | 24.6 | 24.4 | 22.4 | 22.6 | 36.5 | 10.8 | 0.8 | 1.5 |
| 5 | [rural/3046](no_gain/05_rural_3046.jpg) | 62.6 | 29.3 | 33.4 | 33.4 | 31.0 | 28.6 | 58.2 | 8.3 | 0.1 | 1.2 |
| 6 | [urban/2202](no_gain/06_urban_2202.jpg) | 57.0 | 35.6 | 32.8 | 31.5 | 27.1 | 36.4 | 41.8 | 3.8 | 0.6 | 1.4 |

**1. urban/1449**

![urban/1449](no_gain/01_urban_1449.jpg)

**2. urban/3951**

![urban/3951](no_gain/02_urban_3951.jpg)

**3. urban/1975**

![urban/1975](no_gain/03_urban_1975.jpg)

**4. rural/2996**

![rural/2996](no_gain/04_rural_2996.jpg)

**5. rural/3046**

![rural/3046](no_gain/05_rural_3046.jpg)

**6. urban/2202**

![urban/2202](no_gain/06_urban_2202.jpg)

## late

Largest gain from K=1 to K=4, i.e. where steps 2-4 matter most.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2639](late/01_rural_2639.jpg) | 0.0 | 14.7 | 37.9 | 37.8 | 22.5 | 36.6 | 51.8 | 19.9 | 0.4 | 1.6 |
| 2 | [rural/1322](late/02_rural_1322.jpg) | 38.0 | 39.1 | 51.1 | 57.1 | 65.6 | 56.6 | 82.8 | 20.0 | 0.2 | 1.1 |
| 3 | [rural/2830](late/03_rural_2830.jpg) | 5.3 | 0.4 | 5.2 | 12.7 | 19.3 | 8.5 | 25.3 | 4.3 | 0.2 | 1.5 |
| 4 | [urban/1464](late/04_urban_1464.jpg) | 20.7 | 39.2 | 45.2 | 49.9 | 37.1 | 63.7 | 56.8 | 5.0 | 1.3 | 2.2 |
| 5 | [rural/925](late/05_rural_925.jpg) | 52.2 | 63.4 | 70.7 | 72.8 | 66.0 | 73.2 | 91.0 | 44.3 | 0.3 | 1.7 |
| 6 | [rural/81](late/06_rural_81.jpg) | 39.0 | 41.7 | 52.7 | 51.0 | 20.2 | 54.6 | 61.9 | 25.7 | 2.4 | 1.1 |

**1. rural/2639**

![rural/2639](late/01_rural_2639.jpg)

**2. rural/1322**

![rural/1322](late/02_rural_1322.jpg)

**3. rural/2830**

![rural/2830](late/03_rural_2830.jpg)

**4. urban/1464**

![urban/1464](late/04_urban_1464.jpg)

**5. rural/925**

![rural/925](late/05_rural_925.jpg)

**6. rural/81**

![rural/81](late/06_rural_81.jpg)

## uses_z

Most K=4 pixels flip when the memory z is reset before every step.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1827](uses_z/01_urban_1827.jpg) | 29.2 | 28.8 | 26.0 | 26.6 | 21.8 | 27.5 | 41.7 | 1.9 | 9.9 | 21.0 |
| 2 | [urban/3746](uses_z/02_urban_3746.jpg) | 55.7 | 53.5 | 53.3 | 53.1 | 42.9 | 58.4 | 78.4 | 2.0 | 6.7 | 18.2 |
| 3 | [rural/275](uses_z/03_rural_275.jpg) | 44.0 | 42.6 | 43.6 | 44.8 | 24.6 | 49.5 | 54.5 | 18.4 | 6.1 | 4.2 |
| 4 | [rural/3217](uses_z/04_rural_3217.jpg) | 62.6 | 58.8 | 62.7 | 63.9 | 51.6 | 78.2 | 71.4 | 17.3 | 5.7 | 17.3 |
| 5 | [urban/1966](uses_z/05_urban_1966.jpg) | 53.5 | 56.5 | 56.6 | 56.7 | 55.9 | 64.2 | 76.5 | 8.2 | 5.0 | 34.6 |
| 6 | [urban/3868](uses_z/06_urban_3868.jpg) | 70.3 | 48.0 | 50.1 | 52.5 | 46.6 | 66.1 | 60.3 | 6.8 | 4.1 | 10.8 |

**1. urban/1827**

![urban/1827](uses_z/01_urban_1827.jpg)

**2. urban/3746**

![urban/3746](uses_z/02_urban_3746.jpg)

**3. rural/275**

![rural/275](uses_z/03_rural_275.jpg)

**4. rural/3217**

![rural/3217](uses_z/04_rural_3217.jpg)

**5. urban/1966**

![urban/1966](uses_z/05_urban_1966.jpg)

**6. urban/3868**

![urban/3868](uses_z/06_urban_3868.jpg)
