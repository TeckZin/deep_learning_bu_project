# Example panels: attempt11 B0 (d025 seed 1), fold 0

Made by `project_a/cli/examples.py --share` (839 validation images scored; the full-size PNGs and scores.csv stay with the run on SCC). Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, per image, in percent.

| Mean of per-image quality | K=0 (H0) | K=1 | K=2 | K=4 | K=4, z reset |
|---|---|---|---|---|---|
| All scored images | 48.2 | 56.5 | 57.1 | 56.8 | 55.9 |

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
| Rural | 217 | 50.3 -> 61.0 (**+10.7**) | +11.0 | +8.7 | +12.6 | 7% |
| Urban | 310 | 53.9 -> 57.4 (**+3.5**) | +3.9 | +3.0 | +3.1 | 24% |
| Rural, thin roads (1-3% road) | 126 | 46.2 -> 59.9 (**+13.6**) | +14.4 | +10.8 | +16.0 | 8% |
| Rural, medium roads (3-8% road) | 57 | 52.9 -> 61.2 (**+8.2**) | +8.7 | +7.0 | +8.9 | 5% |
| Rural, dense roads (8-100% road) | 34 | 60.9 -> 64.6 (**+3.8**) | +2.5 | +4.2 | +6.3 | 9% |
| Urban, thin roads (1-3% road) | 46 | 39.4 -> 44.6 (**+5.2**) | +5.3 | +5.2 | +5.2 | 37% |
| Urban, medium roads (3-8% road) | 93 | 48.7 -> 54.1 (**+5.4**) | +6.0 | +5.7 | +3.6 | 23% |
| Urban, dense roads (8-100% road) | 171 | 60.7 -> 62.6 (**+1.9**) | +2.3 | +1.0 | +2.3 | 21% |
| H0 quality 0-20 | 28 | 6.7 -> 24.0 (**+17.3**) | +16.8 | +25.7 | +5.8 | 18% |
| H0 quality 20-40 | 82 | 32.2 -> 43.4 (**+11.2**) | +11.3 | +13.5 | +7.1 | 16% |
| H0 quality 40-60 | 213 | 52.0 -> 57.9 (**+5.9**) | +6.6 | +3.7 | +7.6 | 20% |
| H0 quality 60-100 | 204 | 67.3 -> 70.8 (**+3.5**) | +3.8 | +1.0 | +6.5 | 14% |
| Almost no road (< 1%) | 312 | 41.0 -> 53.3 (**+12.3**) | +12.2 | +12.3 | +12.6 | 9% |

## worst

Lowest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2974](worst/01_rural_2974.jpg) | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 |
| 2 | [rural/3025](worst/02_rural_3025.jpg) | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 |
| 3 | [rural/3478](worst/03_rural_3478.jpg) | 0.0 | 0.1 | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 1.1 |
| 4 | [urban/1610](worst/04_urban_1610.jpg) | 0.4 | 0.1 | 0.1 | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 13.1 |
| 5 | [urban/2207](worst/05_urban_2207.jpg) | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 2.0 |
| 6 | [urban/2342](worst/06_urban_2342.jpg) | 5.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.4 |

**1. rural/2974**

![rural/2974](worst/01_rural_2974.jpg)

**2. rural/3025**

![rural/3025](worst/02_rural_3025.jpg)

**3. rural/3478**

![rural/3478](worst/03_rural_3478.jpg)

**4. urban/1610**

![urban/1610](worst/04_urban_1610.jpg)

**5. urban/2207**

![urban/2207](worst/05_urban_2207.jpg)

**6. urban/2342**

![urban/2342](worst/06_urban_2342.jpg)

## best

Highest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/734](best/01_rural_734.jpg) | 65.0 | 84.0 | 84.7 | 85.3 | 80.4 | 86.6 | 98.5 | 62.6 | 0.1 | 1.0 |
| 2 | [rural/697](best/02_rural_697.jpg) | 68.3 | 83.2 | 84.0 | 85.2 | 84.0 | 85.5 | 99.8 | 62.6 | 0.1 | 1.4 |
| 3 | [urban/4165](best/03_urban_4165.jpg) | 75.3 | 84.4 | 85.2 | 85.0 | 83.3 | 97.0 | 99.0 | 34.0 | 0.3 | 11.9 |
| 4 | [rural/1250](best/04_rural_1250.jpg) | 70.1 | 83.4 | 83.1 | 83.8 | 81.0 | 91.6 | 97.4 | 44.0 | 0.4 | 8.9 |
| 5 | [urban/3957](best/05_urban_3957.jpg) | 74.9 | 81.2 | 82.9 | 83.2 | 82.5 | 95.1 | 98.9 | 30.2 | 0.1 | 14.1 |
| 6 | [urban/3951](best/06_urban_3951.jpg) | 78.2 | 81.7 | 83.4 | 82.9 | 80.7 | 95.8 | 97.4 | 29.1 | 0.3 | 13.3 |

**1. rural/734**

![rural/734](best/01_rural_734.jpg)

**2. rural/697**

![rural/697](best/02_rural_697.jpg)

**3. urban/4165**

![urban/4165](best/03_urban_4165.jpg)

**4. rural/1250**

![rural/1250](best/04_rural_1250.jpg)

**5. urban/3957**

![urban/3957](best/05_urban_3957.jpg)

**6. urban/3951**

![urban/3951](best/06_urban_3951.jpg)

## improves

Largest gain from K=0 (H0) to K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2378](improves/01_urban_2378.jpg) | 1.5 | 58.6 | 56.2 | 56.0 | 51.4 | 56.8 | 91.9 | 0.0 | 0.8 | 4.1 |
| 2 | [rural/2708](improves/02_rural_2708.jpg) | 0.0 | 51.2 | 50.3 | 49.8 | 44.1 | 56.2 | 65.8 | 9.6 | 1.7 | 1.4 |
| 3 | [urban/2039](improves/03_urban_2039.jpg) | 13.0 | 53.2 | 60.2 | 57.9 | 64.1 | 65.4 | 79.4 | 6.9 | 0.7 | 3.7 |
| 4 | [rural/2830](improves/04_rural_2830.jpg) | 5.3 | 26.8 | 37.3 | 47.0 | 39.8 | 40.8 | 71.5 | 25.6 | 0.2 | 1.5 |
| 5 | [rural/2614](improves/05_rural_2614.jpg) | 0.9 | 38.7 | 36.9 | 41.4 | 36.8 | 34.3 | 64.6 | 24.1 | 0.3 | 1.0 |
| 6 | [rural/2639](improves/06_rural_2639.jpg) | 0.0 | 24.3 | 29.8 | 38.3 | 34.2 | 36.0 | 52.0 | 23.6 | 0.2 | 1.6 |

**1. urban/2378**

![urban/2378](improves/01_urban_2378.jpg)

**2. rural/2708**

![rural/2708](improves/02_rural_2708.jpg)

**3. urban/2039**

![urban/2039](improves/03_urban_2039.jpg)

**4. rural/2830**

![rural/2830](improves/04_rural_2830.jpg)

**5. rural/2614**

![rural/2614](improves/05_rural_2614.jpg)

**6. rural/2639**

![rural/2639](improves/06_rural_2639.jpg)

## no_gain

Smallest gain from K=0 to K=4 (the refiner makes these worse).

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2697](no_gain/01_rural_2697.jpg) | 76.0 | 59.2 | 49.8 | 20.8 | 50.2 | 25.9 | 23.4 | 4.1 | 3.6 | 11.1 |
| 2 | [rural/3306](no_gain/02_rural_3306.jpg) | 46.6 | 19.4 | 14.9 | 15.5 | 14.7 | 14.2 | 24.7 | 4.7 | 0.1 | 2.5 |
| 3 | [urban/2104](no_gain/03_urban_2104.jpg) | 63.3 | 52.8 | 50.2 | 42.3 | 41.5 | 45.1 | 61.9 | 6.0 | 0.5 | 8.6 |
| 4 | [urban/1933](no_gain/04_urban_1933.jpg) | 56.0 | 42.3 | 41.2 | 36.8 | 31.4 | 43.5 | 48.5 | 2.4 | 7.9 | 14.7 |
| 5 | [urban/3868](no_gain/05_urban_3868.jpg) | 70.3 | 61.8 | 55.5 | 54.2 | 49.4 | 65.7 | 69.7 | 2.1 | 1.4 | 10.8 |
| 6 | [urban/3878](no_gain/06_urban_3878.jpg) | 30.7 | 19.1 | 16.3 | 16.2 | 17.0 | 11.4 | 32.1 | 4.4 | 0.1 | 3.2 |

**1. rural/2697**

![rural/2697](no_gain/01_rural_2697.jpg)

**2. rural/3306**

![rural/3306](no_gain/02_rural_3306.jpg)

**3. urban/2104**

![urban/2104](no_gain/03_urban_2104.jpg)

**4. urban/1933**

![urban/1933](no_gain/04_urban_1933.jpg)

**5. urban/3868**

![urban/3868](no_gain/05_urban_3868.jpg)

**6. urban/3878**

![urban/3878](no_gain/06_urban_3878.jpg)

## late

Largest gain from K=1 to K=4, i.e. where steps 2-4 matter most.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/3023](late/01_rural_3023.jpg) | 9.3 | 10.4 | 26.3 | 34.1 | 35.0 | 28.7 | 54.0 | 17.8 | 0.2 | 1.0 |
| 2 | [rural/2830](late/02_rural_2830.jpg) | 5.3 | 26.8 | 37.3 | 47.0 | 39.8 | 40.8 | 71.5 | 25.6 | 0.2 | 1.5 |
| 3 | [urban/2117](late/03_urban_2117.jpg) | 43.0 | 38.9 | 45.8 | 57.9 | 49.3 | 56.1 | 93.1 | 9.7 | 0.5 | 3.5 |
| 4 | [urban/1947](late/04_urban_1947.jpg) | 22.0 | 45.5 | 54.5 | 59.9 | 53.3 | 66.8 | 79.5 | 13.5 | 0.6 | 1.6 |
| 5 | [rural/2639](late/05_rural_2639.jpg) | 0.0 | 24.3 | 29.8 | 38.3 | 34.2 | 36.0 | 52.0 | 23.6 | 0.2 | 1.6 |
| 6 | [rural/3119](late/06_rural_3119.jpg) | 2.9 | 18.9 | 29.7 | 30.8 | 31.1 | 33.9 | 44.0 | 3.2 | 1.0 | 3.9 |

**1. rural/3023**

![rural/3023](late/01_rural_3023.jpg)

**2. rural/2830**

![rural/2830](late/02_rural_2830.jpg)

**3. urban/2117**

![urban/2117](late/03_urban_2117.jpg)

**4. urban/1947**

![urban/1947](late/04_urban_1947.jpg)

**5. rural/2639**

![rural/2639](late/05_rural_2639.jpg)

**6. rural/3119**

![rural/3119](late/06_rural_3119.jpg)

## uses_z

Most K=4 pixels flip when the memory z is reset before every step.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1933](uses_z/01_urban_1933.jpg) | 56.0 | 42.3 | 41.2 | 36.8 | 31.4 | 43.5 | 48.5 | 2.4 | 7.9 | 14.7 |
| 2 | [urban/2132](uses_z/02_urban_2132.jpg) | 73.0 | 76.7 | 76.1 | 73.6 | 50.6 | 90.5 | 87.3 | 10.9 | 7.7 | 14.5 |
| 3 | [urban/3936](uses_z/03_urban_3936.jpg) | 58.6 | 56.7 | 57.6 | 57.6 | 63.0 | 62.7 | 82.8 | 7.2 | 4.3 | 39.5 |
| 4 | [rural/2697](uses_z/04_rural_2697.jpg) | 76.0 | 59.2 | 49.8 | 20.8 | 50.2 | 25.9 | 23.4 | 4.1 | 3.6 | 11.1 |
| 5 | [urban/1827](uses_z/05_urban_1827.jpg) | 29.2 | 35.7 | 37.8 | 40.7 | 39.3 | 42.3 | 61.3 | 5.9 | 3.6 | 21.0 |
| 6 | [urban/1966](uses_z/06_urban_1966.jpg) | 53.5 | 54.3 | 54.5 | 53.3 | 55.5 | 59.4 | 71.9 | 10.1 | 3.3 | 34.6 |

**1. urban/1933**

![urban/1933](uses_z/01_urban_1933.jpg)

**2. urban/2132**

![urban/2132](uses_z/02_urban_2132.jpg)

**3. urban/3936**

![urban/3936](uses_z/03_urban_3936.jpg)

**4. rural/2697**

![rural/2697](uses_z/04_rural_2697.jpg)

**5. urban/1827**

![urban/1827](uses_z/05_urban_1827.jpg)

**6. urban/1966**

![urban/1966](uses_z/06_urban_1966.jpg)
