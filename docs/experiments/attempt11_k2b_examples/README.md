# Example panels: attempt11 K2b (b0-k2str seed 1), fold 0

Made by `project_a/cli/examples.py --share` (839 validation images scored; the full-size PNGs and scores.csv stay with the run on SCC). Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, per image, in percent.

| Mean of per-image quality | K=0 (H0) | K=1 | K=2 | K=4 | K=4, z reset |
|---|---|---|---|---|---|
| All scored images | 48.2 | 57.6 | 58.9 | 59.0 | 55.7 |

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
| Rural | 217 | 50.3 -> 59.9 (**+9.6**) | +9.6 | +7.8 | +12.2 | 9% |
| Urban | 310 | 53.9 -> 56.6 (**+2.7**) | +3.0 | +2.0 | +2.9 | 24% |
| Rural, thin roads (1-3% road) | 126 | 46.2 -> 57.6 (**+11.3**) | +11.6 | +8.5 | +14.9 | 8% |
| Rural, medium roads (3-8% road) | 57 | 52.9 -> 60.8 (**+7.9**) | +8.2 | +6.4 | +9.2 | 12% |
| Rural, dense roads (8-100% road) | 34 | 60.9 -> 66.9 (**+6.0**) | +4.3 | +8.1 | +7.2 | 6% |
| Urban, thin roads (1-3% road) | 46 | 39.4 -> 41.7 (**+2.4**) | +2.4 | +0.8 | +4.6 | 37% |
| Urban, medium roads (3-8% road) | 93 | 48.7 -> 53.0 (**+4.4**) | +4.6 | +4.3 | +3.7 | 23% |
| Urban, dense roads (8-100% road) | 171 | 60.7 -> 62.5 (**+1.8**) | +2.3 | +1.0 | +1.9 | 20% |
| H0 quality 0-20 | 28 | 6.7 -> 18.7 (**+12.0**) | +11.2 | +18.6 | +4.2 | 14% |
| H0 quality 20-40 | 82 | 32.2 -> 40.4 (**+8.2**) | +7.9 | +9.9 | +6.3 | 18% |
| H0 quality 40-60 | 213 | 52.0 -> 57.6 (**+5.6**) | +6.0 | +3.8 | +7.4 | 19% |
| H0 quality 60-100 | 204 | 67.3 -> 70.7 (**+3.5**) | +3.8 | +0.9 | +6.5 | 16% |
| Almost no road (< 1%) | 312 | 41.0 -> 60.9 (**+19.9**) | +19.8 | +19.5 | +20.9 | 8% |

## worst

Lowest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2639](worst/01_rural_2639.jpg) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.6 |
| 2 | [rural/2708](worst/02_rural_2708.jpg) | 0.0 | 0.0 | 0.0 | 0.0 | 41.7 | 0.0 | 0.0 | 0.0 | 0.7 | 1.4 |
| 3 | [rural/2974](worst/03_rural_2974.jpg) | 1.0 | 0.0 | 0.0 | 0.0 | 2.4 | 0.0 | 0.0 | 0.0 | 0.5 | 2.2 |
| 4 | [rural/3478](worst/04_rural_3478.jpg) | 0.0 | 0.0 | 0.0 | 0.0 | 1.2 | 0.0 | 0.0 | 0.0 | 0.2 | 1.1 |
| 5 | [urban/1449](worst/05_urban_1449.jpg) | 51.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 |
| 6 | [urban/1464](worst/06_urban_1464.jpg) | 20.7 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 |

**1. rural/2639**

![rural/2639](worst/01_rural_2639.jpg)

**2. rural/2708**

![rural/2708](worst/02_rural_2708.jpg)

**3. rural/2974**

![rural/2974](worst/03_rural_2974.jpg)

**4. rural/3478**

![rural/3478](worst/04_rural_3478.jpg)

**5. urban/1449**

![urban/1449](worst/05_urban_1449.jpg)

**6. urban/1464**

![urban/1464](worst/06_urban_1464.jpg)

## best

Highest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/697](best/01_rural_697.jpg) | 68.3 | 84.1 | 83.9 | 84.1 | 84.0 | 84.6 | 99.4 | 60.0 | 0.0 | 1.4 |
| 2 | [rural/3445](best/02_rural_3445.jpg) | 61.5 | 82.1 | 83.8 | 83.8 | 77.9 | 85.1 | 100.0 | 56.4 | 0.1 | 1.1 |
| 3 | [rural/1250](best/03_rural_1250.jpg) | 70.1 | 83.6 | 82.8 | 83.4 | 81.8 | 91.2 | 95.6 | 45.6 | 0.2 | 8.9 |
| 4 | [urban/3957](best/04_urban_3957.jpg) | 74.9 | 81.7 | 82.9 | 83.2 | 81.6 | 95.2 | 99.0 | 29.8 | 0.3 | 14.1 |
| 5 | [rural/602](best/05_rural_602.jpg) | 63.3 | 78.9 | 82.8 | 83.1 | 82.7 | 84.7 | 97.1 | 58.1 | 0.1 | 2.0 |
| 6 | [rural/1204](best/06_rural_1204.jpg) | 62.7 | 81.5 | 81.8 | 83.1 | 80.6 | 82.9 | 97.6 | 61.6 | 0.1 | 1.1 |

**1. rural/697**

![rural/697](best/01_rural_697.jpg)

**2. rural/3445**

![rural/3445](best/02_rural_3445.jpg)

**3. rural/1250**

![rural/1250](best/03_rural_1250.jpg)

**4. urban/3957**

![urban/3957](best/04_urban_3957.jpg)

**5. rural/602**

![rural/602](best/05_rural_602.jpg)

**6. rural/1204**

![rural/1204](best/06_rural_1204.jpg)

## improves

Largest gain from K=0 (H0) to K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2378](improves/01_urban_2378.jpg) | 1.5 | 57.5 | 62.2 | 62.5 | 47.4 | 67.1 | 91.4 | 7.7 | 2.5 | 4.1 |
| 2 | [rural/3023](improves/02_rural_3023.jpg) | 9.3 | 49.2 | 54.8 | 56.6 | 40.0 | 54.3 | 82.7 | 23.4 | 1.0 | 1.0 |
| 3 | [urban/4019](improves/03_urban_4019.jpg) | 32.9 | 69.8 | 70.9 | 70.7 | 67.7 | 68.4 | 94.5 | 40.4 | 0.4 | 2.8 |
| 4 | [rural/1322](improves/04_rural_1322.jpg) | 38.0 | 68.4 | 73.0 | 74.6 | 72.7 | 76.8 | 97.0 | 35.4 | 0.1 | 1.1 |
| 5 | [urban/1669](improves/05_urban_1669.jpg) | 3.1 | 39.9 | 38.3 | 38.7 | 41.5 | 39.5 | 59.3 | 6.0 | 2.8 | 7.7 |
| 6 | [rural/3044](improves/06_rural_3044.jpg) | 44.7 | 76.5 | 80.0 | 80.3 | 75.8 | 82.2 | 99.7 | 46.5 | 0.1 | 1.1 |

**1. urban/2378**

![urban/2378](improves/01_urban_2378.jpg)

**2. rural/3023**

![rural/3023](improves/02_rural_3023.jpg)

**3. urban/4019**

![urban/4019](improves/03_urban_4019.jpg)

**4. rural/1322**

![rural/1322](improves/04_rural_1322.jpg)

**5. urban/1669**

![urban/1669](improves/05_urban_1669.jpg)

**6. rural/3044**

![rural/3044](improves/06_rural_3044.jpg)

## no_gain

Smallest gain from K=0 to K=4 (the refiner makes these worse).

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1449](no_gain/01_urban_1449.jpg) | 51.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 |
| 2 | [urban/3868](no_gain/02_urban_3868.jpg) | 70.3 | 50.9 | 49.5 | 46.1 | 37.4 | 57.2 | 55.1 | 4.8 | 5.3 | 10.8 |
| 3 | [rural/3306](no_gain/03_rural_3306.jpg) | 46.6 | 34.8 | 26.8 | 22.6 | 29.9 | 19.9 | 37.6 | 6.8 | 0.2 | 2.5 |
| 4 | [urban/1947](no_gain/04_urban_1947.jpg) | 22.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.6 |
| 5 | [urban/1464](no_gain/05_urban_1464.jpg) | 20.7 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 |
| 6 | [urban/2365](no_gain/06_urban_2365.jpg) | 30.7 | 13.9 | 9.2 | 10.7 | 9.0 | 7.5 | 21.8 | 1.9 | 0.3 | 6.1 |

**1. urban/1449**

![urban/1449](no_gain/01_urban_1449.jpg)

**2. urban/3868**

![urban/3868](no_gain/02_urban_3868.jpg)

**3. rural/3306**

![rural/3306](no_gain/03_rural_3306.jpg)

**4. urban/1947**

![urban/1947](no_gain/04_urban_1947.jpg)

**5. urban/1464**

![urban/1464](no_gain/05_urban_1464.jpg)

**6. urban/2365**

![urban/2365](no_gain/06_urban_2365.jpg)

## late

Largest gain from K=1 to K=4, i.e. where steps 2-4 matter most.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2039](late/01_urban_2039.jpg) | 13.0 | 3.1 | 16.4 | 20.8 | 20.7 | 12.0 | 48.9 | 0.6 | 0.3 | 3.7 |
| 2 | [rural/2614](late/02_rural_2614.jpg) | 0.9 | 5.4 | 7.2 | 21.4 | 16.2 | 13.0 | 40.2 | 14.3 | 0.1 | 1.0 |
| 3 | [rural/2996](late/03_rural_2996.jpg) | 58.7 | 31.5 | 40.9 | 45.5 | 30.0 | 39.7 | 73.2 | 18.5 | 3.1 | 1.5 |
| 4 | [urban/1413](late/04_urban_1413.jpg) | 37.3 | 30.3 | 40.9 | 44.1 | 47.3 | 39.8 | 72.5 | 12.3 | 0.6 | 3.5 |
| 5 | [rural/3046](late/05_rural_3046.jpg) | 62.6 | 58.1 | 67.5 | 71.1 | 70.7 | 69.2 | 96.4 | 38.2 | 0.1 | 1.2 |
| 6 | [urban/3544](late/06_urban_3544.jpg) | 26.5 | 43.4 | 49.1 | 53.4 | 59.2 | 51.1 | 79.3 | 20.5 | 1.6 | 6.4 |

**1. urban/2039**

![urban/2039](late/01_urban_2039.jpg)

**2. rural/2614**

![rural/2614](late/02_rural_2614.jpg)

**3. rural/2996**

![rural/2996](late/03_rural_2996.jpg)

**4. urban/1413**

![urban/1413](late/04_urban_1413.jpg)

**5. rural/3046**

![rural/3046](late/05_rural_3046.jpg)

**6. urban/3544**

![urban/3544](late/06_urban_3544.jpg)

## uses_z

Most K=4 pixels flip when the memory z is reset before every step.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2333](uses_z/01_urban_2333.jpg) | 49.3 | 37.1 | 34.9 | 44.3 | 25.0 | 50.7 | 59.1 | 6.4 | 11.7 | 5.2 |
| 2 | [urban/2132](uses_z/02_urban_2132.jpg) | 73.0 | 75.8 | 68.2 | 63.1 | 46.8 | 81.8 | 70.6 | 5.3 | 8.7 | 14.5 |
| 3 | [urban/2517](uses_z/03_urban_2517.jpg) | 57.3 | 60.2 | 61.2 | 61.2 | 56.4 | 68.0 | 82.7 | 11.9 | 7.6 | 29.9 |
| 4 | [urban/1966](uses_z/04_urban_1966.jpg) | 53.5 | 57.0 | 58.0 | 58.3 | 55.7 | 65.7 | 78.3 | 9.7 | 7.5 | 34.6 |
| 5 | [urban/2050](uses_z/05_urban_2050.jpg) | 47.3 | 47.0 | 42.2 | 43.6 | 32.2 | 44.8 | 65.6 | 7.8 | 7.4 | 9.4 |
| 6 | [urban/1943](uses_z/06_urban_1943.jpg) | 54.8 | 48.7 | 46.2 | 47.3 | 17.0 | 59.5 | 55.8 | 3.9 | 6.8 | 2.5 |

**1. urban/2333**

![urban/2333](uses_z/01_urban_2333.jpg)

**2. urban/2132**

![urban/2132](uses_z/02_urban_2132.jpg)

**3. urban/2517**

![urban/2517](uses_z/03_urban_2517.jpg)

**4. urban/1966**

![urban/1966](uses_z/04_urban_1966.jpg)

**5. urban/2050**

![urban/2050](uses_z/05_urban_2050.jpg)

**6. urban/1943**

![urban/1943](uses_z/06_urban_1943.jpg)
