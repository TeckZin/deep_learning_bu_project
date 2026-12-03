# Example panels: attempt11 cap2 (b0-cap2 seed 1), fold 0

Made by `project_a/cli/examples.py --share` (839 validation images scored; the full-size PNGs and scores.csv stay with the run on SCC). Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, per image, in percent.

| Mean of per-image quality | K=0 (H0) | K=1 | K=2 | K=4 | K=4, z reset |
|---|---|---|---|---|---|
| All scored images | 48.2 | 53.7 | 56.8 | 58.3 | 57.8 |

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
| Rural | 217 | 50.3 -> 60.3 (**+10.0**) | +10.1 | +7.9 | +12.7 | 10% |
| Urban | 310 | 53.9 -> 56.5 (**+2.6**) | +2.7 | +2.1 | +3.1 | 25% |
| Rural, thin roads (1-3% road) | 126 | 46.2 -> 59.1 (**+12.9**) | +13.5 | +9.7 | +16.1 | 6% |
| Rural, medium roads (3-8% road) | 57 | 52.9 -> 60.2 (**+7.3**) | +7.4 | +6.0 | +8.8 | 16% |
| Rural, dense roads (8-100% road) | 34 | 60.9 -> 64.7 (**+3.8**) | +2.0 | +4.6 | +7.1 | 12% |
| Urban, thin roads (1-3% road) | 46 | 39.4 -> 41.4 (**+2.1**) | +1.6 | +1.5 | +4.2 | 33% |
| Urban, medium roads (3-8% road) | 93 | 48.7 -> 53.3 (**+4.7**) | +4.9 | +4.6 | +4.1 | 26% |
| Urban, dense roads (8-100% road) | 171 | 60.7 -> 62.3 (**+1.6**) | +1.8 | +1.0 | +2.2 | 23% |
| H0 quality 0-20 | 28 | 6.7 -> 19.4 (**+12.7**) | +12.2 | +19.2 | +4.4 | 32% |
| H0 quality 20-40 | 82 | 32.2 -> 41.2 (**+8.9**) | +8.9 | +10.2 | +6.9 | 21% |
| H0 quality 40-60 | 213 | 52.0 -> 57.7 (**+5.7**) | +5.9 | +3.9 | +7.8 | 16% |
| H0 quality 60-100 | 204 | 67.3 -> 70.6 (**+3.3**) | +3.4 | +0.8 | +6.7 | 19% |
| Almost no road (< 1%) | 312 | 41.0 -> 58.7 (**+17.7**) | +17.7 | +17.2 | +18.5 | 9% |

## worst

Lowest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2974](worst/01_rural_2974.jpg) | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 |
| 2 | [rural/3025](worst/02_rural_3025.jpg) | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 |
| 3 | [urban/1572](worst/03_urban_1572.jpg) | 47.6 | 41.7 | 25.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.1 |
| 4 | [urban/1610](worst/04_urban_1610.jpg) | 0.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 13.1 |
| 5 | [urban/1667](worst/05_urban_1667.jpg) | 3.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.6 |
| 6 | [urban/1947](worst/06_urban_1947.jpg) | 22.0 | 12.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.6 |

**1. rural/2974**

![rural/2974](worst/01_rural_2974.jpg)

**2. rural/3025**

![rural/3025](worst/02_rural_3025.jpg)

**3. urban/1572**

![urban/1572](worst/03_urban_1572.jpg)

**4. urban/1610**

![urban/1610](worst/04_urban_1610.jpg)

**5. urban/1667**

![urban/1667](worst/05_urban_1667.jpg)

**6. urban/1947**

![urban/1947](worst/06_urban_1947.jpg)

## best

Highest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/697](best/01_rural_697.jpg) | 68.3 | 79.7 | 84.1 | 84.8 | 85.2 | 85.4 | 99.2 | 61.9 | 0.0 | 1.4 |
| 2 | [rural/1250](best/02_rural_1250.jpg) | 70.1 | 81.1 | 84.5 | 84.5 | 84.4 | 92.3 | 98.0 | 44.8 | 0.2 | 8.9 |
| 3 | [rural/602](best/03_rural_602.jpg) | 63.3 | 74.8 | 83.2 | 84.5 | 78.2 | 86.5 | 97.1 | 60.8 | 0.3 | 2.0 |
| 4 | [rural/734](best/04_rural_734.jpg) | 65.0 | 78.5 | 83.0 | 83.0 | 81.6 | 83.5 | 97.2 | 60.2 | 0.0 | 1.0 |
| 5 | [urban/4165](best/05_urban_4165.jpg) | 75.3 | 79.7 | 82.6 | 82.7 | 83.2 | 94.9 | 98.2 | 28.9 | 0.4 | 11.9 |
| 6 | [urban/3957](best/06_urban_3957.jpg) | 74.9 | 77.9 | 80.6 | 82.3 | 81.0 | 94.7 | 98.8 | 26.6 | 0.1 | 14.1 |

**1. rural/697**

![rural/697](best/01_rural_697.jpg)

**2. rural/1250**

![rural/1250](best/02_rural_1250.jpg)

**3. rural/602**

![rural/602](best/03_rural_602.jpg)

**4. rural/734**

![rural/734](best/04_rural_734.jpg)

**5. urban/4165**

![urban/4165](best/05_urban_4165.jpg)

**6. urban/3957**

![urban/3957](best/06_urban_3957.jpg)

## improves

Largest gain from K=0 (H0) to K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2378](improves/01_urban_2378.jpg) | 1.5 | 18.8 | 44.2 | 65.0 | 68.7 | 69.2 | 100.0 | 2.3 | 0.7 | 4.1 |
| 2 | [rural/2708](improves/02_rural_2708.jpg) | 0.0 | 9.1 | 40.2 | 48.5 | 46.7 | 53.8 | 64.0 | 11.9 | 0.3 | 1.4 |
| 3 | [rural/81](improves/03_rural_81.jpg) | 39.0 | 50.5 | 68.2 | 78.4 | 70.5 | 87.3 | 88.6 | 40.7 | 0.1 | 1.1 |
| 4 | [urban/1669](improves/04_urban_1669.jpg) | 3.1 | 1.7 | 13.8 | 41.3 | 37.2 | 40.6 | 65.6 | 6.7 | 1.3 | 7.7 |
| 5 | [rural/3023](improves/05_rural_3023.jpg) | 9.3 | 7.9 | 26.9 | 47.1 | 32.9 | 40.3 | 72.7 | 25.5 | 0.2 | 1.0 |
| 6 | [urban/4019](improves/06_urban_4019.jpg) | 32.9 | 46.6 | 62.5 | 70.0 | 69.9 | 67.6 | 93.0 | 41.5 | 0.2 | 2.8 |

**1. urban/2378**

![urban/2378](improves/01_urban_2378.jpg)

**2. rural/2708**

![rural/2708](improves/02_rural_2708.jpg)

**3. rural/81**

![rural/81](improves/03_rural_81.jpg)

**4. urban/1669**

![urban/1669](improves/04_urban_1669.jpg)

**5. rural/3023**

![rural/3023](improves/05_rural_3023.jpg)

**6. urban/4019**

![urban/4019](improves/06_urban_4019.jpg)

## no_gain

Smallest gain from K=0 to K=4 (the refiner makes these worse).

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2697](no_gain/01_rural_2697.jpg) | 76.0 | 61.0 | 33.4 | 0.4 | 16.1 | 0.9 | 0.0 | 0.0 | 1.9 | 11.1 |
| 2 | [urban/1449](no_gain/02_urban_1449.jpg) | 51.9 | 49.8 | 18.7 | 0.6 | 0.6 | 0.3 | 1.4 | 0.0 | 0.0 | 1.9 |
| 3 | [urban/1572](no_gain/03_urban_1572.jpg) | 47.6 | 41.7 | 25.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.1 |
| 4 | [rural/3306](no_gain/04_rural_3306.jpg) | 46.6 | 31.8 | 12.3 | 7.6 | 8.3 | 5.4 | 14.7 | 2.3 | 0.1 | 2.5 |
| 5 | [urban/2365](no_gain/05_urban_2365.jpg) | 30.7 | 16.2 | 6.4 | 0.1 | 0.1 | 0.1 | 0.0 | 0.2 | 0.0 | 6.1 |
| 6 | [rural/2897](no_gain/06_rural_2897.jpg) | 61.2 | 60.3 | 57.4 | 37.3 | 50.4 | 34.3 | 61.5 | 8.3 | 0.7 | 3.4 |

**1. rural/2697**

![rural/2697](no_gain/01_rural_2697.jpg)

**2. urban/1449**

![urban/1449](no_gain/02_urban_1449.jpg)

**3. urban/1572**

![urban/1572](no_gain/03_urban_1572.jpg)

**4. rural/3306**

![rural/3306](no_gain/04_rural_3306.jpg)

**5. urban/2365**

![urban/2365](no_gain/05_urban_2365.jpg)

**6. rural/2897**

![rural/2897](no_gain/06_rural_2897.jpg)

## late

Largest gain from K=1 to K=4, i.e. where steps 2-4 matter most.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2378](late/01_urban_2378.jpg) | 1.5 | 18.8 | 44.2 | 65.0 | 68.7 | 69.2 | 100.0 | 2.3 | 0.7 | 4.1 |
| 2 | [urban/1669](late/02_urban_1669.jpg) | 3.1 | 1.7 | 13.8 | 41.3 | 37.2 | 40.6 | 65.6 | 6.7 | 1.3 | 7.7 |
| 3 | [rural/2708](late/03_rural_2708.jpg) | 0.0 | 9.1 | 40.2 | 48.5 | 46.7 | 53.8 | 64.0 | 11.9 | 0.3 | 1.4 |
| 4 | [rural/3023](late/04_rural_3023.jpg) | 9.3 | 7.9 | 26.9 | 47.1 | 32.9 | 40.3 | 72.7 | 25.5 | 0.2 | 1.0 |
| 5 | [rural/2614](late/05_rural_2614.jpg) | 0.9 | 5.0 | 10.9 | 36.7 | 34.2 | 29.1 | 62.8 | 16.5 | 0.2 | 1.0 |
| 6 | [rural/81](late/06_rural_81.jpg) | 39.0 | 50.5 | 68.2 | 78.4 | 70.5 | 87.3 | 88.6 | 40.7 | 0.1 | 1.1 |

**1. urban/2378**

![urban/2378](late/01_urban_2378.jpg)

**2. urban/1669**

![urban/1669](late/02_urban_1669.jpg)

**3. rural/2708**

![rural/2708](late/03_rural_2708.jpg)

**4. rural/3023**

![rural/3023](late/04_rural_3023.jpg)

**5. rural/2614**

![rural/2614](late/05_rural_2614.jpg)

**6. rural/81**

![rural/81](late/06_rural_81.jpg)

## uses_z

Most K=4 pixels flip when the memory z is reset before every step.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/3936](uses_z/01_urban_3936.jpg) | 58.6 | 60.8 | 60.5 | 54.9 | 59.8 | 57.9 | 81.6 | 7.6 | 4.6 | 39.5 |
| 2 | [urban/2517](uses_z/02_urban_2517.jpg) | 57.3 | 57.8 | 58.4 | 58.7 | 57.3 | 66.5 | 78.9 | 9.1 | 3.4 | 29.9 |
| 3 | [urban/1966](uses_z/03_urban_1966.jpg) | 53.5 | 53.9 | 55.2 | 56.4 | 55.4 | 62.8 | 76.7 | 10.1 | 3.1 | 34.6 |
| 4 | [urban/2064](uses_z/04_urban_2064.jpg) | 52.2 | 56.9 | 61.2 | 64.8 | 63.4 | 71.5 | 87.4 | 14.2 | 3.0 | 7.9 |
| 5 | [urban/4112](uses_z/05_urban_4112.jpg) | 66.8 | 65.7 | 64.5 | 65.4 | 63.2 | 76.6 | 88.7 | 2.3 | 2.7 | 36.5 |
| 6 | [urban/1933](uses_z/06_urban_1933.jpg) | 56.0 | 53.3 | 47.5 | 39.6 | 38.1 | 40.8 | 61.9 | 3.2 | 2.6 | 14.7 |

**1. urban/3936**

![urban/3936](uses_z/01_urban_3936.jpg)

**2. urban/2517**

![urban/2517](uses_z/02_urban_2517.jpg)

**3. urban/1966**

![urban/1966](uses_z/03_urban_1966.jpg)

**4. urban/2064**

![urban/2064](uses_z/04_urban_2064.jpg)

**5. urban/4112**

![urban/4112](uses_z/05_urban_4112.jpg)

**6. urban/1933**

![urban/1933](uses_z/06_urban_1933.jpg)
