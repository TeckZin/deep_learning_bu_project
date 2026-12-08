# Example panels: unetmid-e80 (attempt11-k2b-unetmid-e80, seed 0), fold 0

Made by `project_a/cli/examples.py --share` (839 validation images scored; the full-size PNGs and scores.csv stay with the run on SCC). Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, per image, in percent.

| Mean of per-image quality | K=0 (H0) | K=1 | K=2 | K=4 | K=4, z reset |
|---|---|---|---|---|---|
| All scored images | 48.2 | 60.0 | 61.5 | 61.6 | 59.6 |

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
| Rural | 217 | 50.3 -> 62.0 (**+11.7**) | +11.9 | +9.6 | +14.3 | 10% |
| Urban | 310 | 53.9 -> 57.3 (**+3.3**) | +3.6 | +2.4 | +4.2 | 24% |
| Rural, thin roads (1-3% road) | 126 | 46.2 -> 60.6 (**+14.3**) | +15.1 | +11.1 | +17.3 | 10% |
| Rural, medium roads (3-8% road) | 57 | 52.9 -> 62.4 (**+9.5**) | +9.7 | +8.4 | +10.8 | 9% |
| Rural, dense roads (8-100% road) | 34 | 60.9 -> 66.5 (**+5.7**) | +4.1 | +6.1 | +9.0 | 15% |
| Urban, thin roads (1-3% road) | 46 | 39.4 -> 43.1 (**+3.7**) | +3.6 | +2.4 | +5.9 | 30% |
| Urban, medium roads (3-8% road) | 93 | 48.7 -> 53.5 (**+4.9**) | +4.8 | +4.8 | +5.0 | 25% |
| Urban, dense roads (8-100% road) | 171 | 60.7 -> 63.1 (**+2.4**) | +2.9 | +1.1 | +3.3 | 22% |
| H0 quality 0-20 | 28 | 6.7 -> 22.5 (**+15.8**) | +15.2 | +24.6 | +4.3 | 25% |
| H0 quality 20-40 | 82 | 32.2 -> 42.9 (**+10.7**) | +10.8 | +12.2 | +8.1 | 17% |
| H0 quality 40-60 | 212 | 51.9 -> 58.8 (**+6.8**) | +7.2 | +4.8 | +9.0 | 17% |
| H0 quality 60-100 | 205 | 67.3 -> 71.2 (**+4.0**) | +4.2 | +0.6 | +8.3 | 20% |
| Almost no road (< 1%) | 312 | 41.0 -> 65.6 (**+24.6**) | +24.6 | +24.3 | +25.3 | 8% |

## worst

Lowest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2614](worst/01_rural_2614.jpg) | 0.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 |
| 2 | [rural/3025](worst/02_rural_3025.jpg) | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 |
| 3 | [rural/887](worst/03_rural_887.jpg) | 38.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.4 |
| 4 | [urban/1413](worst/04_urban_1413.jpg) | 37.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3.5 |
| 5 | [urban/1449](worst/05_urban_1449.jpg) | 51.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 |
| 6 | [urban/1464](worst/06_urban_1464.jpg) | 20.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 |

**1. rural/2614**

![rural/2614](worst/01_rural_2614.jpg)

**2. rural/3025**

![rural/3025](worst/02_rural_3025.jpg)

**3. rural/887**

![rural/887](worst/03_rural_887.jpg)

**4. urban/1413**

![urban/1413](worst/04_urban_1413.jpg)

**5. urban/1449**

![urban/1449](worst/05_urban_1449.jpg)

**6. urban/1464**

![urban/1464](worst/06_urban_1464.jpg)

## best

Highest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/734](best/01_rural_734.jpg) | 65.0 | 84.7 | 85.9 | 86.3 | 85.1 | 87.3 | 99.1 | 64.5 | 0.0 | 1.0 |
| 2 | [urban/4165](best/02_urban_4165.jpg) | 75.3 | 85.0 | 85.7 | 85.9 | 86.6 | 96.9 | 99.8 | 37.9 | 0.1 | 11.9 |
| 3 | [rural/1204](best/03_rural_1204.jpg) | 62.7 | 84.9 | 85.7 | 85.8 | 83.2 | 85.9 | 99.5 | 65.2 | 0.1 | 1.1 |
| 4 | [rural/1280](best/04_rural_1280.jpg) | 73.7 | 84.1 | 85.1 | 85.8 | 85.0 | 90.2 | 97.4 | 57.5 | 0.0 | 2.1 |
| 5 | [urban/3951](best/05_urban_3951.jpg) | 78.2 | 85.7 | 85.6 | 85.7 | 85.6 | 96.2 | 98.6 | 39.9 | 0.2 | 13.3 |
| 6 | [rural/697](best/06_rural_697.jpg) | 68.3 | 83.6 | 85.8 | 85.4 | 79.0 | 85.7 | 99.8 | 63.1 | 0.2 | 1.4 |

**1. rural/734**

![rural/734](best/01_rural_734.jpg)

**2. urban/4165**

![urban/4165](best/02_urban_4165.jpg)

**3. rural/1204**

![rural/1204](best/03_rural_1204.jpg)

**4. rural/1280**

![rural/1280](best/04_rural_1280.jpg)

**5. urban/3951**

![urban/3951](best/05_urban_3951.jpg)

**6. rural/697**

![rural/697](best/06_rural_697.jpg)

## improves

Largest gain from K=0 (H0) to K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2378](improves/01_urban_2378.jpg) | 1.5 | 62.3 | 60.7 | 61.5 | 53.9 | 64.7 | 97.1 | 0.0 | 1.2 | 4.1 |
| 2 | [rural/3023](improves/02_rural_3023.jpg) | 9.3 | 59.5 | 63.9 | 62.9 | 50.7 | 62.5 | 88.3 | 26.0 | 0.5 | 1.0 |
| 3 | [rural/2708](improves/03_rural_2708.jpg) | 0.0 | 40.4 | 42.3 | 49.7 | 45.4 | 58.4 | 62.6 | 8.7 | 0.6 | 1.4 |
| 4 | [rural/2639](improves/04_rural_2639.jpg) | 0.0 | 39.8 | 42.0 | 45.3 | 42.7 | 43.5 | 67.5 | 16.7 | 0.1 | 1.6 |
| 5 | [rural/81](improves/05_rural_81.jpg) | 39.0 | 83.9 | 85.4 | 83.9 | 84.1 | 91.5 | 90.7 | 54.8 | 0.0 | 1.1 |
| 6 | [rural/540](improves/06_rural_540.jpg) | 23.5 | 62.3 | 65.0 | 68.0 | 62.5 | 63.0 | 87.2 | 51.6 | 0.4 | 1.7 |

**1. urban/2378**

![urban/2378](improves/01_urban_2378.jpg)

**2. rural/3023**

![rural/3023](improves/02_rural_3023.jpg)

**3. rural/2708**

![rural/2708](improves/03_rural_2708.jpg)

**4. rural/2639**

![rural/2639](improves/04_rural_2639.jpg)

**5. rural/81**

![rural/81](improves/05_rural_81.jpg)

**6. rural/540**

![rural/540](improves/06_rural_540.jpg)

## no_gain

Smallest gain from K=0 to K=4 (the refiner makes these worse).

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/3607](no_gain/01_urban_3607.jpg) | 53.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4.7 |
| 2 | [urban/1449](no_gain/02_urban_1449.jpg) | 51.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 |
| 3 | [urban/1975](no_gain/03_urban_1975.jpg) | 58.7 | 16.3 | 15.4 | 15.4 | 13.6 | 16.3 | 22.7 | 2.0 | 4.2 | 2.1 |
| 4 | [rural/887](no_gain/04_rural_887.jpg) | 38.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.4 |
| 5 | [urban/1413](no_gain/05_urban_1413.jpg) | 37.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3.5 |
| 6 | [urban/3868](no_gain/06_urban_3868.jpg) | 70.3 | 37.3 | 38.7 | 37.6 | 33.9 | 39.5 | 56.4 | 4.5 | 2.6 | 10.8 |

**1. urban/3607**

![urban/3607](no_gain/01_urban_3607.jpg)

**2. urban/1449**

![urban/1449](no_gain/02_urban_1449.jpg)

**3. urban/1975**

![urban/1975](no_gain/03_urban_1975.jpg)

**4. rural/887**

![rural/887](no_gain/04_rural_887.jpg)

**5. urban/1413**

![urban/1413](no_gain/05_urban_1413.jpg)

**6. urban/3868**

![urban/3868](no_gain/06_urban_3868.jpg)

## late

Largest gain from K=1 to K=4, i.e. where steps 2-4 matter most.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1771](late/01_urban_1771.jpg) | 33.1 | 39.5 | 53.8 | 59.5 | 62.4 | 60.3 | 86.9 | 16.3 | 0.2 | 1.4 |
| 2 | [rural/2830](late/02_rural_2830.jpg) | 5.3 | 21.8 | 37.0 | 38.7 | 15.2 | 31.3 | 62.9 | 21.0 | 4.4 | 1.5 |
| 3 | [urban/3778](late/03_urban_3778.jpg) | 52.3 | 52.0 | 61.3 | 65.8 | 62.4 | 71.0 | 89.5 | 17.1 | 0.5 | 6.3 |
| 4 | [urban/2202](late/04_urban_2202.jpg) | 56.9 | 57.0 | 62.1 | 69.1 | 51.9 | 81.7 | 84.0 | 15.3 | 0.6 | 1.4 |
| 5 | [urban/3927](late/05_urban_3927.jpg) | 60.9 | 62.1 | 69.0 | 72.9 | 59.8 | 85.3 | 90.4 | 15.8 | 1.6 | 6.9 |
| 6 | [urban/1734](late/06_urban_1734.jpg) | 7.1 | 24.4 | 31.4 | 34.9 | 34.4 | 33.3 | 54.5 | 9.2 | 1.5 | 5.7 |

**1. urban/1771**

![urban/1771](late/01_urban_1771.jpg)

**2. rural/2830**

![rural/2830](late/02_rural_2830.jpg)

**3. urban/3778**

![urban/3778](late/03_urban_3778.jpg)

**4. urban/2202**

![urban/2202](late/04_urban_2202.jpg)

**5. urban/3927**

![urban/3927](late/05_urban_3927.jpg)

**6. urban/1734**

![urban/1734](late/06_urban_1734.jpg)

## uses_z

Most K=4 pixels flip when the memory z is reset before every step.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1827](uses_z/01_urban_1827.jpg) | 29.2 | 35.5 | 33.8 | 34.9 | 28.0 | 37.3 | 51.4 | 4.4 | 9.7 | 21.0 |
| 2 | [urban/1966](uses_z/02_urban_1966.jpg) | 53.5 | 59.1 | 60.6 | 60.6 | 58.1 | 68.1 | 78.8 | 14.4 | 6.1 | 34.6 |
| 3 | [urban/1933](uses_z/03_urban_1933.jpg) | 56.0 | 42.9 | 36.9 | 37.9 | 53.2 | 48.6 | 43.7 | 2.6 | 5.9 | 14.7 |
| 4 | [urban/4037](uses_z/04_urban_4037.jpg) | 68.0 | 64.5 | 63.5 | 61.5 | 58.4 | 78.0 | 68.2 | 10.0 | 5.1 | 19.8 |
| 5 | [urban/3746](uses_z/05_urban_3746.jpg) | 55.7 | 58.5 | 58.9 | 58.4 | 55.3 | 64.5 | 84.5 | 4.1 | 4.8 | 18.2 |
| 6 | [urban/2050](uses_z/06_urban_2050.jpg) | 47.3 | 26.8 | 21.6 | 22.0 | 34.7 | 22.1 | 36.3 | 0.1 | 4.6 | 9.4 |

**1. urban/1827**

![urban/1827](uses_z/01_urban_1827.jpg)

**2. urban/1966**

![urban/1966](uses_z/02_urban_1966.jpg)

**3. urban/1933**

![urban/1933](uses_z/03_urban_1933.jpg)

**4. urban/4037**

![urban/4037](uses_z/04_urban_4037.jpg)

**5. urban/3746**

![urban/3746](uses_z/05_urban_3746.jpg)

**6. urban/2050**

![urban/2050](uses_z/06_urban_2050.jpg)
