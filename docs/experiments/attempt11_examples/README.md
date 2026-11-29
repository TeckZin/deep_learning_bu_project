# Example panels: attempt11 (head C, seed 0), fold 0

Made by `project_a/cli/examples.py --share` (839 validation images scored; the full-size PNGs and scores.csv stay with the run on SCC). Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, per image, in percent.

| Mean of per-image quality | K=0 (H0) | K=1 | K=2 | K=4 | K=4, z reset |
|---|---|---|---|---|---|
| All scored images | 48.2 | 57.3 | 58.1 | 58.4 | 56.5 |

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
| Rural | 217 | 50.3 -> 60.3 (**+10.1**) | +10.2 | +9.1 | +11.2 | 8% |
| Urban | 310 | 53.9 -> 56.9 (**+3.0**) | +2.1 | +5.9 | +0.9 | 18% |
| Rural, thin roads (1-3% road) | 126 | 46.2 -> 58.6 (**+12.3**) | +12.8 | +10.0 | +14.8 | 6% |
| Rural, medium roads (3-8% road) | 57 | 52.9 -> 60.7 (**+7.8**) | +8.0 | +6.9 | +8.8 | 11% |
| Rural, dense roads (8-100% road) | 34 | 60.9 -> 66.2 (**+5.3**) | +4.2 | +9.4 | +2.0 | 12% |
| Urban, thin roads (1-3% road) | 46 | 39.4 -> 44.0 (**+4.6**) | +3.3 | +7.2 | +4.2 | 26% |
| Urban, medium roads (3-8% road) | 93 | 48.7 -> 53.0 (**+4.4**) | +3.5 | +7.0 | +2.5 | 18% |
| Urban, dense roads (8-100% road) | 171 | 60.7 -> 62.5 (**+1.8**) | +1.0 | +4.9 | -1.0 | 16% |
| H0 quality 0-20 | 28 | 6.7 -> 14.4 (**+7.7**) | +6.7 | +12.3 | +3.2 | 29% |
| H0 quality 20-40 | 82 | 32.2 -> 42.8 (**+10.6**) | +10.2 | +13.5 | +7.1 | 11% |
| H0 quality 40-60 | 213 | 52.0 -> 58.5 (**+6.6**) | +5.9 | +7.6 | +6.8 | 12% |
| H0 quality 60-100 | 204 | 67.3 -> 70.4 (**+3.1**) | +2.9 | +3.6 | +2.9 | 16% |
| Almost no road (< 1%) | 312 | 41.0 -> 58.6 (**+17.6**) | +17.6 | +17.3 | +18.1 | 10% |

## worst

Lowest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2708](worst/01_rural_2708.jpg) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 1.4 |
| 2 | [rural/2974](worst/02_rural_2974.jpg) | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 |
| 3 | [rural/3025](worst/03_rural_3025.jpg) | 1.3 | 0.0 | 0.0 | 0.0 | 3.7 | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 |
| 4 | [rural/3119](worst/04_rural_3119.jpg) | 2.9 | 1.9 | 0.0 | 0.0 | 1.8 | 0.0 | 0.0 | 0.0 | 1.0 | 3.9 |
| 5 | [urban/2039](worst/05_urban_2039.jpg) | 13.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3.7 |
| 6 | [urban/2207](worst/06_urban_2207.jpg) | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9 | 2.0 |

**1. rural/2708**

![rural/2708](worst/01_rural_2708.jpg)

**2. rural/2974**

![rural/2974](worst/02_rural_2974.jpg)

**3. rural/3025**

![rural/3025](worst/03_rural_3025.jpg)

**4. rural/3119**

![rural/3119](worst/04_rural_3119.jpg)

**5. urban/2039**

![urban/2039](worst/05_urban_2039.jpg)

**6. urban/2207**

![urban/2207](worst/06_urban_2207.jpg)

## best

Highest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/1204](best/01_rural_1204.jpg) | 62.7 | 83.8 | 84.4 | 85.5 | 78.8 | 85.6 | 99.7 | 64.1 | 0.1 | 1.1 |
| 2 | [rural/697](best/02_rural_697.jpg) | 68.3 | 84.3 | 84.0 | 84.0 | 82.3 | 84.6 | 98.9 | 60.3 | 0.1 | 1.4 |
| 3 | [rural/3445](best/03_rural_3445.jpg) | 61.5 | 81.8 | 82.0 | 83.5 | 67.8 | 84.8 | 99.9 | 55.7 | 0.2 | 1.1 |
| 4 | [rural/259](best/04_rural_259.jpg) | 59.6 | 82.3 | 81.9 | 81.9 | 78.4 | 87.6 | 99.8 | 40.5 | 0.4 | 2.7 |
| 5 | [rural/734](best/05_rural_734.jpg) | 65.0 | 82.1 | 81.4 | 81.3 | 79.6 | 81.7 | 95.5 | 59.2 | 0.1 | 1.0 |
| 6 | [rural/1250](best/06_rural_1250.jpg) | 70.1 | 80.8 | 81.1 | 81.3 | 78.7 | 92.2 | 98.3 | 28.4 | 0.4 | 8.9 |

**1. rural/1204**

![rural/1204](best/01_rural_1204.jpg)

**2. rural/697**

![rural/697](best/02_rural_697.jpg)

**3. rural/3445**

![rural/3445](best/03_rural_3445.jpg)

**4. rural/259**

![rural/259](best/04_rural_259.jpg)

**5. rural/734**

![rural/734](best/05_rural_734.jpg)

**6. rural/1250**

![rural/1250](best/06_rural_1250.jpg)

## improves

Largest gain from K=0 (H0) to K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2378](improves/01_urban_2378.jpg) | 1.5 | 49.9 | 57.5 | 60.7 | 58.3 | 64.2 | 91.1 | 6.4 | 2.2 | 4.1 |
| 2 | [rural/2639](improves/02_rural_2639.jpg) | 0.0 | 40.3 | 42.5 | 42.2 | 43.6 | 37.9 | 65.9 | 17.2 | 0.2 | 1.6 |
| 3 | [rural/1322](improves/03_rural_1322.jpg) | 38.0 | 74.2 | 75.5 | 74.9 | 73.7 | 78.4 | 95.8 | 34.6 | 0.2 | 1.1 |
| 4 | [urban/4019](improves/04_urban_4019.jpg) | 32.9 | 68.1 | 67.8 | 67.1 | 65.0 | 64.0 | 89.8 | 40.9 | 0.5 | 2.8 |
| 5 | [rural/3044](improves/05_rural_3044.jpg) | 44.7 | 77.3 | 79.3 | 78.8 | 78.3 | 80.7 | 99.7 | 42.9 | 0.1 | 1.1 |
| 6 | [urban/3520](improves/06_urban_3520.jpg) | 34.3 | 62.5 | 63.2 | 63.3 | 63.7 | 61.9 | 83.3 | 37.0 | 0.5 | 2.7 |

**1. urban/2378**

![urban/2378](improves/01_urban_2378.jpg)

**2. rural/2639**

![rural/2639](improves/02_rural_2639.jpg)

**3. rural/1322**

![rural/1322](improves/03_rural_1322.jpg)

**4. urban/4019**

![urban/4019](improves/04_urban_4019.jpg)

**5. rural/3044**

![rural/3044](improves/05_rural_3044.jpg)

**6. urban/3520**

![urban/3520](improves/06_urban_3520.jpg)

## no_gain

Smallest gain from K=0 to K=4 (the refiner makes these worse).

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/4165](no_gain/01_urban_4165.jpg) | 75.3 | 63.0 | 61.0 | 59.6 | 38.1 | 65.7 | 87.6 | 2.4 | 3.4 | 11.9 |
| 2 | [urban/2039](no_gain/02_urban_2039.jpg) | 13.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3.7 |
| 3 | [urban/1747](no_gain/03_urban_1747.jpg) | 40.0 | 28.5 | 26.2 | 27.1 | 23.3 | 23.1 | 51.7 | 0.1 | 1.4 | 1.1 |
| 4 | [urban/1943](no_gain/04_urban_1943.jpg) | 54.8 | 44.4 | 43.4 | 43.2 | 45.3 | 52.8 | 54.3 | 2.8 | 0.5 | 2.5 |
| 5 | [urban/3951](no_gain/05_urban_3951.jpg) | 78.2 | 67.5 | 66.7 | 67.2 | 42.7 | 78.1 | 91.8 | 3.1 | 4.9 | 13.3 |
| 6 | [rural/2559](no_gain/06_rural_2559.jpg) | 67.3 | 60.3 | 56.9 | 56.5 | 54.1 | 55.8 | 83.2 | 18.1 | 0.3 | 2.9 |

**1. urban/4165**

![urban/4165](no_gain/01_urban_4165.jpg)

**2. urban/2039**

![urban/2039](no_gain/02_urban_2039.jpg)

**3. urban/1747**

![urban/1747](no_gain/03_urban_1747.jpg)

**4. urban/1943**

![urban/1943](no_gain/04_urban_1943.jpg)

**5. urban/3951**

![urban/3951](no_gain/05_urban_3951.jpg)

**6. rural/2559**

![rural/2559](no_gain/06_rural_2559.jpg)

## late

Largest gain from K=1 to K=4, i.e. where steps 2-4 matter most.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2378](late/01_urban_2378.jpg) | 1.5 | 49.9 | 57.5 | 60.7 | 58.3 | 64.2 | 91.1 | 6.4 | 2.2 | 4.1 |
| 2 | [rural/3306](late/02_rural_3306.jpg) | 46.6 | 44.8 | 49.7 | 50.1 | 35.5 | 47.2 | 79.2 | 13.7 | 0.5 | 2.5 |
| 3 | [urban/3878](late/03_urban_3878.jpg) | 30.7 | 23.4 | 27.1 | 28.0 | 21.6 | 21.4 | 51.8 | 8.7 | 0.2 | 3.2 |
| 4 | [urban/2064](late/04_urban_2064.jpg) | 52.2 | 55.2 | 58.5 | 59.7 | 60.0 | 66.0 | 81.1 | 12.1 | 1.4 | 7.9 |
| 5 | [rural/3052](late/05_rural_3052.jpg) | 38.2 | 37.9 | 39.9 | 42.4 | 32.7 | 39.7 | 64.5 | 15.8 | 0.5 | 1.7 |
| 6 | [urban/1570](late/06_urban_1570.jpg) | 45.4 | 56.4 | 58.8 | 60.7 | 60.1 | 65.9 | 86.8 | 8.8 | 1.9 | 9.1 |

**1. urban/2378**

![urban/2378](late/01_urban_2378.jpg)

**2. rural/3306**

![rural/3306](late/02_rural_3306.jpg)

**3. urban/3878**

![urban/3878](late/03_urban_3878.jpg)

**4. urban/2064**

![urban/2064](late/04_urban_2064.jpg)

**5. rural/3052**

![rural/3052](late/05_rural_3052.jpg)

**6. urban/1570**

![urban/1570](late/06_urban_1570.jpg)

## uses_z

Most K=4 pixels flip when the memory z is reset before every step.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2486](uses_z/01_urban_2486.jpg) | 51.2 | 53.3 | 54.0 | 54.2 | 54.8 | 61.8 | 76.6 | 1.5 | 6.1 | 25.0 |
| 2 | [urban/1767](uses_z/02_urban_1767.jpg) | 57.4 | 55.4 | 55.7 | 56.1 | 49.6 | 60.3 | 84.2 | 3.4 | 5.1 | 16.8 |
| 3 | [urban/3951](uses_z/03_urban_3951.jpg) | 78.2 | 67.5 | 66.7 | 67.2 | 42.7 | 78.1 | 91.8 | 3.1 | 4.9 | 13.3 |
| 4 | [urban/1989](uses_z/04_urban_1989.jpg) | 60.1 | 58.3 | 58.1 | 58.0 | 48.2 | 65.2 | 78.6 | 9.0 | 4.5 | 11.2 |
| 5 | [urban/1669](uses_z/05_urban_1669.jpg) | 3.1 | 8.7 | 9.3 | 10.2 | 31.6 | 9.1 | 16.2 | 3.8 | 4.3 | 7.7 |
| 6 | [urban/1903](uses_z/06_urban_1903.jpg) | 53.5 | 55.9 | 56.0 | 56.2 | 58.9 | 60.9 | 82.4 | 5.2 | 4.3 | 20.6 |

**1. urban/2486**

![urban/2486](uses_z/01_urban_2486.jpg)

**2. urban/1767**

![urban/1767](uses_z/02_urban_1767.jpg)

**3. urban/3951**

![urban/3951](uses_z/03_urban_3951.jpg)

**4. urban/1989**

![urban/1989](uses_z/04_urban_1989.jpg)

**5. urban/1669**

![urban/1669](uses_z/05_urban_1669.jpg)

**6. urban/1903**

![urban/1903](uses_z/06_urban_1903.jpg)
