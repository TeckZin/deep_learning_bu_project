# Example panels: T2-e80 (attempt11-k2b-t2-e80, seed 0), fold 0

Made by `project_a/cli/examples.py --share` (839 validation images scored; the full-size PNGs and scores.csv stay with the run on SCC). Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, per image, in percent.

| Mean of per-image quality | K=0 (H0) | K=1 | K=2 | K=4 | K=4, z reset |
|---|---|---|---|---|---|
| All scored images | 48.2 | 58.8 | 59.9 | 60.4 | 57.7 |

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
| Rural | 217 | 50.3 -> 61.4 (**+11.1**) | +11.8 | +8.5 | +13.5 | 12% |
| Urban | 310 | 53.9 -> 58.1 (**+4.1**) | +4.7 | +3.3 | +3.9 | 27% |
| Rural, thin roads (1-3% road) | 126 | 46.2 -> 59.4 (**+13.2**) | +14.3 | +9.1 | +16.3 | 8% |
| Rural, medium roads (3-8% road) | 57 | 52.9 -> 62.1 (**+9.2**) | +9.8 | +7.4 | +10.4 | 16% |
| Rural, dense roads (8-100% road) | 34 | 60.9 -> 67.8 (**+7.0**) | +5.7 | +7.9 | +8.6 | 18% |
| Urban, thin roads (1-3% road) | 46 | 39.4 -> 43.3 (**+3.9**) | +3.8 | +3.0 | +5.7 | 39% |
| Urban, medium roads (3-8% road) | 93 | 48.7 -> 54.3 (**+5.6**) | +6.2 | +5.1 | +5.0 | 26% |
| Urban, dense roads (8-100% road) | 171 | 60.7 -> 64.1 (**+3.4**) | +4.2 | +2.4 | +2.9 | 24% |
| H0 quality 0-20 | 28 | 6.7 -> 20.7 (**+14.0**) | +13.3 | +21.5 | +4.8 | 25% |
| H0 quality 20-40 | 82 | 32.2 -> 45.1 (**+12.9**) | +13.5 | +14.8 | +8.6 | 16% |
| H0 quality 40-60 | 213 | 52.0 -> 58.7 (**+6.7**) | +7.5 | +4.1 | +8.5 | 21% |
| H0 quality 60-100 | 204 | 67.3 -> 71.3 (**+4.0**) | +4.6 | +0.8 | +7.4 | 22% |
| Almost no road (< 1%) | 312 | 41.0 -> 62.0 (**+21.0**) | +21.0 | +20.6 | +21.5 | 10% |

## worst

Lowest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2614](worst/01_rural_2614.jpg) | 0.9 | 0.0 | 0.0 | 0.0 | 3.9 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 |
| 2 | [rural/2639](worst/02_rural_2639.jpg) | 0.0 | 4.0 | 4.7 | 0.0 | 8.6 | 0.0 | 0.0 | 0.0 | 0.1 | 1.6 |
| 3 | [rural/2974](worst/03_rural_2974.jpg) | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 |
| 4 | [rural/2996](worst/04_rural_2996.jpg) | 58.7 | 2.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.8 | 1.5 |
| 5 | [rural/3025](worst/05_rural_3025.jpg) | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 |
| 6 | [rural/408](worst/06_rural_408.jpg) | 31.8 | 0.0 | 0.0 | 0.0 | 7.4 | 0.0 | 0.0 | 0.0 | 0.1 | 1.2 |

**1. rural/2614**

![rural/2614](worst/01_rural_2614.jpg)

**2. rural/2639**

![rural/2639](worst/02_rural_2639.jpg)

**3. rural/2974**

![rural/2974](worst/03_rural_2974.jpg)

**4. rural/2996**

![rural/2996](worst/04_rural_2996.jpg)

**5. rural/3025**

![rural/3025](worst/05_rural_3025.jpg)

**6. rural/408**

![rural/408](worst/06_rural_408.jpg)

## best

Highest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/734](best/01_rural_734.jpg) | 65.0 | 85.3 | 86.0 | 86.1 | 85.3 | 87.1 | 98.8 | 64.5 | 0.0 | 1.0 |
| 2 | [rural/697](best/02_rural_697.jpg) | 68.3 | 85.2 | 85.2 | 85.7 | 83.7 | 85.9 | 99.9 | 63.6 | 0.1 | 1.4 |
| 3 | [rural/1250](best/03_rural_1250.jpg) | 70.1 | 83.8 | 84.7 | 85.0 | 82.9 | 92.8 | 98.7 | 44.8 | 0.3 | 8.9 |
| 4 | [rural/1280](best/04_rural_1280.jpg) | 73.7 | 81.1 | 83.1 | 85.0 | 81.4 | 90.8 | 97.9 | 51.0 | 0.2 | 2.1 |
| 5 | [rural/1204](best/05_rural_1204.jpg) | 62.7 | 82.9 | 84.0 | 84.9 | 80.8 | 85.2 | 98.1 | 64.3 | 0.1 | 1.1 |
| 6 | [rural/502](best/06_rural_502.jpg) | 60.5 | 83.8 | 84.1 | 84.1 | 75.5 | 87.0 | 99.9 | 53.2 | 0.2 | 1.7 |

**1. rural/734**

![rural/734](best/01_rural_734.jpg)

**2. rural/697**

![rural/697](best/02_rural_697.jpg)

**3. rural/1250**

![rural/1250](best/03_rural_1250.jpg)

**4. rural/1280**

![rural/1280](best/04_rural_1280.jpg)

**5. rural/1204**

![rural/1204](best/05_rural_1204.jpg)

**6. rural/502**

![rural/502](best/06_rural_502.jpg)

## improves

Largest gain from K=0 (H0) to K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2708](improves/01_rural_2708.jpg) | 0.0 | 51.3 | 52.7 | 57.8 | 61.1 | 66.0 | 74.6 | 12.1 | 0.3 | 1.4 |
| 2 | [urban/2378](improves/02_urban_2378.jpg) | 1.5 | 56.3 | 56.1 | 59.0 | 52.3 | 61.1 | 91.2 | 5.4 | 1.4 | 4.1 |
| 3 | [rural/3023](improves/03_rural_3023.jpg) | 9.3 | 49.8 | 54.0 | 53.9 | 53.4 | 52.7 | 77.1 | 21.9 | 0.4 | 1.0 |
| 4 | [rural/81](improves/04_rural_81.jpg) | 39.0 | 83.6 | 83.5 | 83.1 | 72.7 | 90.2 | 91.6 | 52.5 | 0.1 | 1.1 |
| 5 | [rural/540](improves/05_rural_540.jpg) | 23.5 | 63.0 | 65.8 | 67.2 | 61.8 | 62.8 | 89.0 | 45.3 | 0.5 | 1.7 |
| 6 | [urban/1667](improves/06_urban_1667.jpg) | 3.6 | 29.7 | 37.8 | 41.2 | 34.7 | 38.0 | 61.2 | 19.2 | 1.6 | 2.6 |

**1. rural/2708**

![rural/2708](improves/01_rural_2708.jpg)

**2. urban/2378**

![urban/2378](improves/02_urban_2378.jpg)

**3. rural/3023**

![rural/3023](improves/03_rural_3023.jpg)

**4. rural/81**

![rural/81](improves/04_rural_81.jpg)

**5. rural/540**

![rural/540](improves/05_rural_540.jpg)

**6. urban/1667**

![urban/1667](improves/06_urban_1667.jpg)

## no_gain

Smallest gain from K=0 to K=4 (the refiner makes these worse).

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2996](no_gain/01_rural_2996.jpg) | 58.7 | 2.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.8 | 1.5 |
| 2 | [urban/1449](no_gain/02_urban_1449.jpg) | 51.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 |
| 3 | [rural/3306](no_gain/03_rural_3306.jpg) | 46.6 | 11.1 | 12.0 | 10.7 | 13.7 | 10.4 | 16.4 | 3.0 | 0.1 | 2.5 |
| 4 | [rural/408](no_gain/04_rural_408.jpg) | 31.8 | 0.0 | 0.0 | 0.0 | 7.4 | 0.0 | 0.0 | 0.0 | 0.1 | 1.2 |
| 5 | [urban/3878](no_gain/05_urban_3878.jpg) | 30.7 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.1 | 0.0 | 3.2 |
| 6 | [urban/1975](no_gain/06_urban_1975.jpg) | 58.7 | 31.7 | 32.3 | 31.4 | 34.7 | 37.8 | 39.8 | 2.8 | 0.9 | 2.1 |

**1. rural/2996**

![rural/2996](no_gain/01_rural_2996.jpg)

**2. urban/1449**

![urban/1449](no_gain/02_urban_1449.jpg)

**3. rural/3306**

![rural/3306](no_gain/03_rural_3306.jpg)

**4. rural/408**

![rural/408](no_gain/04_rural_408.jpg)

**5. urban/3878**

![urban/3878](no_gain/05_urban_3878.jpg)

**6. urban/1975**

![urban/1975](no_gain/06_urban_1975.jpg)

## late

Largest gain from K=1 to K=4, i.e. where steps 2-4 matter most.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/275](late/01_rural_275.jpg) | 44.0 | 26.1 | 36.8 | 39.4 | 15.3 | 42.2 | 49.9 | 16.7 | 15.4 | 4.2 |
| 2 | [urban/2440](late/02_urban_2440.jpg) | 46.4 | 49.1 | 54.6 | 61.8 | 59.2 | 62.1 | 98.9 | 5.2 | 0.4 | 3.0 |
| 3 | [urban/1771](late/03_urban_1771.jpg) | 33.1 | 46.9 | 56.1 | 59.0 | 51.3 | 60.8 | 85.3 | 15.0 | 0.3 | 1.4 |
| 4 | [urban/2187](late/04_urban_2187.jpg) | 31.5 | 40.5 | 45.5 | 52.1 | 31.4 | 56.1 | 71.3 | 13.1 | 4.0 | 2.8 |
| 5 | [urban/1667](late/05_urban_1667.jpg) | 3.6 | 29.7 | 37.8 | 41.2 | 34.7 | 38.0 | 61.2 | 19.2 | 1.6 | 2.6 |
| 6 | [urban/3544](late/06_urban_3544.jpg) | 26.5 | 50.0 | 57.1 | 60.3 | 64.0 | 60.5 | 82.7 | 26.2 | 1.0 | 6.4 |

**1. rural/275**

![rural/275](late/01_rural_275.jpg)

**2. urban/2440**

![urban/2440](late/02_urban_2440.jpg)

**3. urban/1771**

![urban/1771](late/03_urban_1771.jpg)

**4. urban/2187**

![urban/2187](late/04_urban_2187.jpg)

**5. urban/1667**

![urban/1667](late/05_urban_1667.jpg)

**6. urban/3544**

![urban/3544](late/06_urban_3544.jpg)

## uses_z

Most K=4 pixels flip when the memory z is reset before every step.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/275](uses_z/01_rural_275.jpg) | 44.0 | 26.1 | 36.8 | 39.4 | 15.3 | 42.2 | 49.9 | 16.7 | 15.4 | 4.2 |
| 2 | [urban/1827](uses_z/02_urban_1827.jpg) | 29.2 | 39.3 | 38.2 | 38.8 | 32.0 | 44.0 | 52.7 | 5.0 | 13.1 | 21.0 |
| 3 | [urban/2517](uses_z/03_urban_2517.jpg) | 57.3 | 59.5 | 60.9 | 61.0 | 55.6 | 69.1 | 80.4 | 11.8 | 6.8 | 29.9 |
| 4 | [urban/1966](uses_z/04_urban_1966.jpg) | 53.5 | 56.9 | 58.6 | 57.8 | 58.2 | 66.3 | 75.7 | 9.6 | 6.1 | 34.6 |
| 5 | [urban/3746](uses_z/05_urban_3746.jpg) | 55.7 | 58.7 | 59.5 | 59.0 | 51.6 | 65.5 | 85.3 | 3.0 | 5.3 | 18.2 |
| 6 | [urban/1552](uses_z/06_urban_1552.jpg) | 62.0 | 57.7 | 58.3 | 59.0 | 53.4 | 71.8 | 74.5 | 3.7 | 4.8 | 29.3 |

**1. rural/275**

![rural/275](uses_z/01_rural_275.jpg)

**2. urban/1827**

![urban/1827](uses_z/02_urban_1827.jpg)

**3. urban/2517**

![urban/2517](uses_z/03_urban_2517.jpg)

**4. urban/1966**

![urban/1966](uses_z/04_urban_1966.jpg)

**5. urban/3746**

![urban/3746](uses_z/05_urban_3746.jpg)

**6. urban/1552**

![urban/1552](uses_z/06_urban_1552.jpg)
