# Example panels: attempt11-k2b-t2-unetmid-spade-imglr3-e80 (C: SPADE + T2 + imglr3), EMA, fold 0

Made by `project_a/cli/examples.py --share` (839 validation images scored; the full-size PNGs and scores.csv stay with the run on SCC). Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, per image, in percent.

| Mean of per-image quality | K=0 (H0) | K=1 | K=2 | K=4 | K=4, z reset |
|---|---|---|---|---|---|
| All scored images | 48.2 | 59.2 | 60.7 | 61.0 | 57.3 |

This averages each image's own score, so near-empty images count as much as busy ones. The fold metric in the results docs counts pixels over all images together and is different.

How to read a panel (three rows of four tiles):

- Row 1: image, truth (LoveDA classes, road = yellow), prediction at K=0 and K=1.
- Row 2: prediction at K=2, K=4, K=4 with z reset before every step, and how much the road probability changes when z is reset (black = no change, orange = large).
- Row 3: road probability at K=0, 1, 2, 4 (dark purple = 0, yellow = 1).
- Prediction colors: white = road hit, red = false road, blue = missed road, black = background, gray = no-data.

Categories: [worst](#worst), [best](#best), [improves](#improves), [no_gain](#no_gain), [late](#late), [uses_z](#uses_z), [random](#random)

## Where it helps and where it hurts

Change from H0 (K=0) to K=4, as means of per-image scores. Images with under 1% road are left out of every row but the last; there an empty truth and an empty prediction score 100, so that row mostly measures removed false road. The last column is the share of images that get worse by more than 1 point.

| Group | Images | Quality H0 -> K=4 | IoU | clDice | BIoU | Worse by >1 |
|---|---|---|---|---|---|---|
| Rural | 217 | 50.3 -> 62.4 (**+12.2**) | +12.5 | +10.3 | +14.2 | 9% |
| Urban | 310 | 53.9 -> 58.3 (**+4.3**) | +4.6 | +4.1 | +4.1 | 20% |
| Rural, thin roads (1-3% road) | 126 | 46.2 -> 60.3 (**+14.0**) | +14.7 | +10.9 | +17.0 | 8% |
| Rural, medium roads (3-8% road) | 57 | 52.9 -> 63.6 (**+10.7**) | +11.1 | +9.7 | +11.2 | 9% |
| Rural, dense roads (8-100% road) | 34 | 60.9 -> 68.6 (**+7.7**) | +6.5 | +8.8 | +9.1 | 12% |
| Urban, thin roads (1-3% road) | 46 | 39.4 -> 43.8 (**+4.4**) | +4.2 | +4.1 | +5.4 | 26% |
| Urban, medium roads (3-8% road) | 93 | 48.7 -> 54.7 (**+6.0**) | +6.4 | +6.3 | +4.7 | 25% |
| Urban, dense roads (8-100% road) | 171 | 60.7 -> 64.1 (**+3.4**) | +3.7 | +2.8 | +3.4 | 16% |
| H0 quality 0-20 | 28 | 6.7 -> 19.1 (**+12.4**) | +11.4 | +19.5 | +4.2 | 25% |
| H0 quality 20-40 | 82 | 32.2 -> 45.6 (**+13.4**) | +13.4 | +16.4 | +8.6 | 16% |
| H0 quality 40-60 | 213 | 52.0 -> 59.3 (**+7.3**) | +7.8 | +5.6 | +8.7 | 15% |
| H0 quality 60-100 | 204 | 67.3 -> 72.1 (**+4.8**) | +5.1 | +2.0 | +8.3 | 14% |
| Almost no road (< 1%) | 312 | 41.0 -> 62.8 (**+21.8**) | +21.8 | +21.5 | +22.2 | 8% |

## worst

Lowest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2614](worst/01_rural_2614.jpg) | 0.9 | 0.0 | 0.0 | 0.0 | 16.4 | 0.0 | 0.0 | 0.0 | 0.1 | 1.0 |
| 2 | [rural/2639](worst/02_rural_2639.jpg) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.6 |
| 3 | [rural/2974](worst/03_rural_2974.jpg) | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 |
| 4 | [rural/3025](worst/04_rural_3025.jpg) | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 |
| 5 | [urban/1449](worst/05_urban_1449.jpg) | 51.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 |
| 6 | [urban/1610](worst/06_urban_1610.jpg) | 0.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 13.1 |

**1. rural/2614**

![rural/2614](worst/01_rural_2614.jpg)

**2. rural/2639**

![rural/2639](worst/02_rural_2639.jpg)

**3. rural/2974**

![rural/2974](worst/03_rural_2974.jpg)

**4. rural/3025**

![rural/3025](worst/04_rural_3025.jpg)

**5. urban/1449**

![urban/1449](worst/05_urban_1449.jpg)

**6. urban/1610**

![urban/1610](worst/06_urban_1610.jpg)

## best

Highest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/1280](best/01_rural_1280.jpg) | 73.7 | 85.3 | 86.8 | 86.9 | 82.6 | 92.2 | 97.8 | 57.3 | 0.2 | 2.1 |
| 2 | [rural/697](best/02_rural_697.jpg) | 68.3 | 85.6 | 86.3 | 86.5 | 79.3 | 86.7 | 99.7 | 65.9 | 0.2 | 1.4 |
| 3 | [rural/602](best/03_rural_602.jpg) | 63.3 | 87.2 | 86.6 | 86.4 | 81.6 | 88.0 | 98.2 | 64.9 | 0.2 | 2.0 |
| 4 | [urban/4165](best/04_urban_4165.jpg) | 75.3 | 83.6 | 84.1 | 85.5 | 84.5 | 97.0 | 99.9 | 34.9 | 0.2 | 11.9 |
| 5 | [rural/1250](best/05_rural_1250.jpg) | 70.1 | 83.1 | 84.6 | 84.8 | 84.2 | 92.7 | 98.5 | 44.8 | 0.1 | 8.9 |
| 6 | [rural/2697](best/06_rural_2697.jpg) | 76.0 | 81.3 | 84.0 | 84.6 | 78.8 | 97.1 | 100.0 | 30.5 | 0.7 | 11.1 |

**1. rural/1280**

![rural/1280](best/01_rural_1280.jpg)

**2. rural/697**

![rural/697](best/02_rural_697.jpg)

**3. rural/602**

![rural/602](best/03_rural_602.jpg)

**4. urban/4165**

![urban/4165](best/04_urban_4165.jpg)

**5. rural/1250**

![rural/1250](best/05_rural_1250.jpg)

**6. rural/2697**

![rural/2697](best/06_rural_2697.jpg)

## improves

Largest gain from K=0 (H0) to K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2378](improves/01_urban_2378.jpg) | 1.5 | 60.9 | 60.2 | 62.8 | 54.1 | 64.6 | 98.8 | 4.5 | 1.2 | 4.1 |
| 2 | [rural/3023](improves/02_rural_3023.jpg) | 9.3 | 59.3 | 62.5 | 63.0 | 63.9 | 61.6 | 89.1 | 27.6 | 0.2 | 1.0 |
| 3 | [rural/81](improves/03_rural_81.jpg) | 39.0 | 82.7 | 83.6 | 83.4 | 84.2 | 90.7 | 93.4 | 49.9 | 0.0 | 1.1 |
| 4 | [rural/540](improves/04_rural_540.jpg) | 23.5 | 51.9 | 64.1 | 66.1 | 63.4 | 61.1 | 86.7 | 47.7 | 0.3 | 1.7 |
| 5 | [urban/4019](improves/05_urban_4019.jpg) | 32.9 | 72.1 | 70.8 | 69.7 | 71.4 | 67.3 | 92.1 | 42.2 | 0.3 | 2.8 |
| 6 | [rural/1322](improves/06_rural_1322.jpg) | 38.0 | 73.0 | 74.8 | 74.8 | 75.8 | 76.9 | 97.4 | 35.5 | 0.1 | 1.1 |

**1. urban/2378**

![urban/2378](improves/01_urban_2378.jpg)

**2. rural/3023**

![rural/3023](improves/02_rural_3023.jpg)

**3. rural/81**

![rural/81](improves/03_rural_81.jpg)

**4. rural/540**

![rural/540](improves/04_rural_540.jpg)

**5. urban/4019**

![urban/4019](improves/05_urban_4019.jpg)

**6. rural/1322**

![rural/1322](improves/06_rural_1322.jpg)

## no_gain

Smallest gain from K=0 to K=4 (the refiner makes these worse).

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1449](no_gain/01_urban_1449.jpg) | 51.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 |
| 2 | [rural/3306](no_gain/02_rural_3306.jpg) | 46.6 | 9.9 | 10.5 | 10.4 | 6.0 | 8.6 | 18.1 | 3.7 | 0.1 | 2.5 |
| 3 | [rural/2996](no_gain/03_rural_2996.jpg) | 58.7 | 18.8 | 20.8 | 27.0 | 40.9 | 23.9 | 43.3 | 10.3 | 0.3 | 1.5 |
| 4 | [urban/1947](no_gain/04_urban_1947.jpg) | 22.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.6 |
| 5 | [rural/887](no_gain/05_rural_887.jpg) | 38.1 | 6.0 | 14.9 | 16.7 | 5.8 | 11.3 | 29.3 | 11.3 | 0.1 | 1.4 |
| 6 | [urban/1678](no_gain/06_urban_1678.jpg) | 74.7 | 53.9 | 49.2 | 54.3 | 26.8 | 52.7 | 90.7 | 3.8 | 11.3 | 30.8 |

**1. urban/1449**

![urban/1449](no_gain/01_urban_1449.jpg)

**2. rural/3306**

![rural/3306](no_gain/02_rural_3306.jpg)

**3. rural/2996**

![rural/2996](no_gain/03_rural_2996.jpg)

**4. urban/1947**

![urban/1947](no_gain/04_urban_1947.jpg)

**5. rural/887**

![rural/887](no_gain/05_rural_887.jpg)

**6. urban/1678**

![urban/1678](no_gain/06_urban_1678.jpg)

## late

Largest gain from K=1 to K=4, i.e. where steps 2-4 matter most.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/540](late/01_rural_540.jpg) | 23.5 | 51.9 | 64.1 | 66.1 | 63.4 | 61.1 | 86.7 | 47.7 | 0.3 | 1.7 |
| 2 | [rural/741](late/02_rural_741.jpg) | 28.4 | 41.1 | 45.8 | 52.0 | 42.8 | 45.0 | 77.7 | 30.9 | 0.8 | 4.0 |
| 3 | [rural/1248](late/03_rural_1248.jpg) | 17.0 | 38.2 | 46.7 | 49.0 | 47.1 | 43.8 | 72.4 | 27.1 | 0.4 | 1.3 |
| 4 | [rural/887](late/04_rural_887.jpg) | 38.1 | 6.0 | 14.9 | 16.7 | 5.8 | 11.3 | 29.3 | 11.3 | 0.1 | 1.4 |
| 5 | [urban/3607](late/05_urban_3607.jpg) | 53.9 | 35.4 | 42.5 | 46.0 | 43.0 | 45.1 | 77.5 | 0.8 | 1.6 | 4.7 |
| 6 | [urban/3660](late/06_urban_3660.jpg) | 50.1 | 55.9 | 60.1 | 65.8 | 34.2 | 74.3 | 83.9 | 17.5 | 4.1 | 3.0 |

**1. rural/540**

![rural/540](late/01_rural_540.jpg)

**2. rural/741**

![rural/741](late/02_rural_741.jpg)

**3. rural/1248**

![rural/1248](late/03_rural_1248.jpg)

**4. rural/887**

![rural/887](late/04_rural_887.jpg)

**5. urban/3607**

![urban/3607](late/05_urban_3607.jpg)

**6. urban/3660**

![urban/3660](late/06_urban_3660.jpg)

## uses_z

Most K=4 pixels flip when the memory z is reset before every step.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1678](uses_z/01_urban_1678.jpg) | 74.7 | 53.9 | 49.2 | 54.3 | 26.8 | 52.7 | 90.7 | 3.8 | 11.3 | 30.8 |
| 2 | [urban/3868](uses_z/02_urban_3868.jpg) | 70.3 | 54.4 | 55.2 | 55.7 | 37.7 | 64.6 | 74.7 | 4.6 | 6.4 | 10.8 |
| 3 | [urban/1933](uses_z/03_urban_1933.jpg) | 56.0 | 49.8 | 48.0 | 46.9 | 29.5 | 48.4 | 72.8 | 4.4 | 6.0 | 14.7 |
| 4 | [rural/275](uses_z/04_rural_275.jpg) | 44.0 | 41.5 | 41.5 | 43.0 | 27.7 | 48.2 | 51.9 | 16.8 | 5.2 | 4.2 |
| 5 | [urban/3746](uses_z/05_urban_3746.jpg) | 55.7 | 57.5 | 58.3 | 58.2 | 50.9 | 62.7 | 87.5 | 3.0 | 5.2 | 18.2 |
| 6 | [urban/2050](uses_z/06_urban_2050.jpg) | 47.3 | 39.7 | 40.4 | 41.8 | 35.4 | 42.5 | 65.7 | 4.1 | 4.7 | 9.4 |

**1. urban/1678**

![urban/1678](uses_z/01_urban_1678.jpg)

**2. urban/3868**

![urban/3868](uses_z/02_urban_3868.jpg)

**3. urban/1933**

![urban/1933](uses_z/03_urban_1933.jpg)

**4. rural/275**

![rural/275](uses_z/04_rural_275.jpg)

**5. urban/3746**

![urban/3746](uses_z/05_urban_3746.jpg)

**6. urban/2050**

![urban/2050](uses_z/06_urban_2050.jpg)

## random

A seeded random sample of the scored images (not picked by score).

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2378](random/01_urban_2378.jpg) | 1.5 | 60.9 | 60.2 | 62.8 | 54.1 | 64.6 | 98.8 | 4.5 | 1.2 | 4.1 |
| 2 | [urban/3569](random/02_urban_3569.jpg) | 64.4 | 65.4 | 66.4 | 68.1 | 64.2 | 73.7 | 84.0 | 30.2 | 0.1 | 1.8 |
| 3 | [rural/2576](random/03_rural_2576.jpg) | 52.9 | 64.7 | 67.2 | 69.0 | 60.2 | 71.6 | 85.9 | 37.1 | 1.1 | 4.7 |
| 4 | [urban/1629](random/04_urban_1629.jpg) | 48.5 | 55.5 | 55.3 | 56.4 | 48.4 | 59.0 | 82.7 | 10.6 | 0.9 | 2.9 |
| 5 | [urban/4160](random/05_urban_4160.jpg) | 27.2 | 32.6 | 34.3 | 36.4 | 37.5 | 30.4 | 67.6 | 4.7 | 1.3 | 3.2 |
| 6 | [urban/3982](random/06_urban_3982.jpg) | 75.3 | 80.7 | 80.8 | 81.2 | 80.0 | 95.3 | 99.6 | 18.6 | 0.2 | 14.5 |

**1. urban/2378**

![urban/2378](random/01_urban_2378.jpg)

**2. urban/3569**

![urban/3569](random/02_urban_3569.jpg)

**3. rural/2576**

![rural/2576](random/03_rural_2576.jpg)

**4. urban/1629**

![urban/1629](random/04_urban_1629.jpg)

**5. urban/4160**

![urban/4160](random/05_urban_4160.jpg)

**6. urban/3982**

![urban/3982](random/06_urban_3982.jpg)
