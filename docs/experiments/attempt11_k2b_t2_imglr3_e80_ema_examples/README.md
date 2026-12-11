# Example panels: attempt11-k2b-t2-imglr3-e80 (reference model; presented model is C), EMA, fold 0

Made by `project_a/cli/examples.py --share` (839 validation images scored; the full-size PNGs and scores.csv stay with the run on SCC). Quality = 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU, per image, in percent.

| Mean of per-image quality | K=0 (H0) | K=1 | K=2 | K=4 | K=4, z reset |
|---|---|---|---|---|---|
| All scored images | 48.2 | 59.9 | 60.9 | 61.2 | 58.1 |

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
| Rural | 217 | 50.3 -> 62.0 (**+11.8**) | +12.1 | +9.6 | +14.2 | 10% |
| Urban | 310 | 53.9 -> 57.9 (**+4.0**) | +4.4 | +3.3 | +4.1 | 24% |
| Rural, thin roads (1-3% road) | 126 | 46.2 -> 60.2 (**+14.0**) | +14.8 | +10.6 | +17.0 | 10% |
| Rural, medium roads (3-8% road) | 57 | 52.9 -> 62.2 (**+9.3**) | +9.6 | +7.8 | +10.6 | 11% |
| Rural, dense roads (8-100% road) | 34 | 60.9 -> 68.6 (**+7.8**) | +6.3 | +9.1 | +9.6 | 9% |
| Urban, thin roads (1-3% road) | 46 | 39.4 -> 42.1 (**+2.7**) | +2.5 | +1.6 | +5.1 | 39% |
| Urban, medium roads (3-8% road) | 93 | 48.7 -> 54.3 (**+5.7**) | +6.3 | +5.1 | +4.9 | 26% |
| Urban, dense roads (8-100% road) | 171 | 60.7 -> 64.1 (**+3.4**) | +3.8 | +2.8 | +3.4 | 19% |
| H0 quality 0-20 | 28 | 6.7 -> 24.0 (**+17.3**) | +16.1 | +26.3 | +6.9 | 18% |
| H0 quality 20-40 | 82 | 32.2 -> 42.5 (**+10.3**) | +10.7 | +11.3 | +7.7 | 21% |
| H0 quality 40-60 | 212 | 51.9 -> 59.6 (**+7.6**) | +8.3 | +5.7 | +9.0 | 17% |
| H0 quality 60-100 | 205 | 67.3 -> 71.3 (**+4.1**) | +4.3 | +1.2 | +7.8 | 18% |
| Almost no road (< 1%) | 312 | 41.0 -> 63.9 (**+22.9**) | +22.9 | +22.8 | +23.2 | 9% |

## worst

Lowest quality at K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2639](worst/01_rural_2639.jpg) | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 1.6 |
| 2 | [rural/2974](worst/02_rural_2974.jpg) | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 |
| 3 | [rural/3025](worst/03_rural_3025.jpg) | 1.3 | 0.0 | 0.0 | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 |
| 4 | [urban/1413](worst/04_urban_1413.jpg) | 37.3 | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3.5 |
| 5 | [urban/1449](worst/05_urban_1449.jpg) | 51.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 |
| 6 | [urban/1464](worst/06_urban_1464.jpg) | 20.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 |

**1. rural/2639**

![rural/2639](worst/01_rural_2639.jpg)

**2. rural/2974**

![rural/2974](worst/02_rural_2974.jpg)

**3. rural/3025**

![rural/3025](worst/03_rural_3025.jpg)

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
| 1 | [urban/4165](best/01_urban_4165.jpg) | 75.3 | 86.0 | 83.1 | 86.8 | 82.5 | 97.7 | 99.1 | 41.2 | 0.5 | 11.9 |
| 2 | [rural/697](best/02_rural_697.jpg) | 68.3 | 85.9 | 86.5 | 86.7 | 82.7 | 87.1 | 99.5 | 66.7 | 0.1 | 1.4 |
| 3 | [rural/1250](best/03_rural_1250.jpg) | 70.1 | 82.9 | 84.3 | 86.0 | 85.1 | 93.3 | 99.1 | 47.9 | 0.2 | 8.9 |
| 4 | [urban/3982](best/04_urban_3982.jpg) | 75.3 | 86.3 | 86.2 | 85.5 | 83.1 | 97.2 | 99.8 | 34.8 | 0.2 | 14.5 |
| 5 | [urban/3951](best/05_urban_3951.jpg) | 78.2 | 84.2 | 82.9 | 85.5 | 78.5 | 96.3 | 98.9 | 38.1 | 0.7 | 13.3 |
| 6 | [rural/1204](best/06_rural_1204.jpg) | 62.7 | 84.5 | 84.7 | 84.6 | 79.0 | 84.4 | 99.7 | 62.6 | 0.1 | 1.1 |

**1. urban/4165**

![urban/4165](best/01_urban_4165.jpg)

**2. rural/697**

![rural/697](best/02_rural_697.jpg)

**3. rural/1250**

![rural/1250](best/03_rural_1250.jpg)

**4. urban/3982**

![urban/3982](best/04_urban_3982.jpg)

**5. urban/3951**

![urban/3951](best/05_urban_3951.jpg)

**6. rural/1204**

![rural/1204](best/06_rural_1204.jpg)

## improves

Largest gain from K=0 (H0) to K=4.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2708](improves/01_rural_2708.jpg) | 0.0 | 52.5 | 73.7 | 80.5 | 45.0 | 88.0 | 96.9 | 37.2 | 1.3 | 1.4 |
| 2 | [urban/2378](improves/02_urban_2378.jpg) | 1.5 | 56.0 | 57.8 | 57.1 | 47.3 | 58.3 | 93.3 | 0.0 | 1.2 | 4.1 |
| 3 | [rural/81](improves/03_rural_81.jpg) | 39.0 | 82.7 | 83.5 | 83.9 | 69.6 | 90.8 | 94.4 | 50.9 | 0.2 | 1.1 |
| 4 | [rural/540](improves/04_rural_540.jpg) | 23.5 | 61.3 | 66.0 | 67.4 | 63.9 | 63.2 | 89.0 | 45.6 | 0.3 | 1.7 |
| 5 | [rural/645](improves/05_rural_645.jpg) | 29.7 | 61.3 | 65.3 | 70.1 | 60.5 | 69.2 | 96.7 | 32.4 | 0.4 | 1.5 |
| 6 | [rural/1322](improves/06_rural_1322.jpg) | 38.0 | 68.6 | 75.6 | 76.3 | 75.1 | 79.3 | 97.8 | 36.2 | 0.1 | 1.1 |

**1. rural/2708**

![rural/2708](improves/01_rural_2708.jpg)

**2. urban/2378**

![urban/2378](improves/02_urban_2378.jpg)

**3. rural/81**

![rural/81](improves/03_rural_81.jpg)

**4. rural/540**

![rural/540](improves/04_rural_540.jpg)

**5. rural/645**

![rural/645](improves/05_rural_645.jpg)

**6. rural/1322**

![rural/1322](improves/06_rural_1322.jpg)

## no_gain

Smallest gain from K=0 to K=4 (the refiner makes these worse).

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1449](no_gain/01_urban_1449.jpg) | 51.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 |
| 2 | [urban/1413](no_gain/02_urban_1413.jpg) | 37.3 | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3.5 |
| 3 | [rural/2996](no_gain/03_rural_2996.jpg) | 58.7 | 24.3 | 21.9 | 22.1 | 18.8 | 22.1 | 29.8 | 10.4 | 0.2 | 1.5 |
| 4 | [urban/1975](no_gain/04_urban_1975.jpg) | 58.7 | 18.6 | 22.4 | 22.9 | 29.0 | 27.0 | 30.3 | 1.7 | 2.4 | 2.1 |
| 5 | [urban/3878](no_gain/05_urban_3878.jpg) | 30.8 | 0.0 | 0.0 | 0.0 | 1.5 | 0.0 | 0.0 | 0.0 | 0.0 | 3.2 |
| 6 | [rural/2965](no_gain/06_rural_2965.jpg) | 62.1 | 38.2 | 36.7 | 37.1 | 38.6 | 46.7 | 42.7 | 4.6 | 0.4 | 1.5 |

**1. urban/1449**

![urban/1449](no_gain/01_urban_1449.jpg)

**2. urban/1413**

![urban/1413](no_gain/02_urban_1413.jpg)

**3. rural/2996**

![rural/2996](no_gain/03_rural_2996.jpg)

**4. urban/1975**

![urban/1975](no_gain/04_urban_1975.jpg)

**5. urban/3878**

![urban/3878](no_gain/05_urban_3878.jpg)

**6. rural/2965**

![rural/2965](no_gain/06_rural_2965.jpg)

## late

Largest gain from K=1 to K=4, i.e. where steps 2-4 matter most.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [rural/2708](late/01_rural_2708.jpg) | 0.0 | 52.5 | 73.7 | 80.5 | 45.0 | 88.0 | 96.9 | 37.2 | 1.3 | 1.4 |
| 2 | [rural/3046](late/02_rural_3046.jpg) | 62.6 | 35.1 | 43.3 | 55.4 | 52.0 | 50.7 | 83.5 | 24.8 | 0.2 | 1.2 |
| 3 | [rural/2614](late/03_rural_2614.jpg) | 0.8 | 9.6 | 20.8 | 20.9 | 27.3 | 16.2 | 27.9 | 22.2 | 0.1 | 1.0 |
| 4 | [rural/3298](late/04_rural_3298.jpg) | 31.5 | 56.1 | 64.6 | 66.0 | 53.5 | 62.3 | 94.4 | 32.4 | 0.2 | 1.2 |
| 5 | [rural/2830](late/05_rural_2830.jpg) | 5.3 | 16.9 | 25.7 | 26.7 | 24.5 | 13.3 | 56.1 | 16.1 | 1.2 | 1.5 |
| 6 | [urban/1595](late/06_urban_1595.jpg) | 32.9 | 36.4 | 41.0 | 45.5 | 33.0 | 43.8 | 68.5 | 15.3 | 2.3 | 8.6 |

**1. rural/2708**

![rural/2708](late/01_rural_2708.jpg)

**2. rural/3046**

![rural/3046](late/02_rural_3046.jpg)

**3. rural/2614**

![rural/2614](late/03_rural_2614.jpg)

**4. rural/3298**

![rural/3298](late/04_rural_3298.jpg)

**5. rural/2830**

![rural/2830](late/05_rural_2830.jpg)

**6. urban/1595**

![urban/1595](late/06_urban_1595.jpg)

## uses_z

Most K=4 pixels flip when the memory z is reset before every step.

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/1827](uses_z/01_urban_1827.jpg) | 29.2 | 30.5 | 30.0 | 29.9 | 30.0 | 34.8 | 40.1 | 2.3 | 10.1 | 21.0 |
| 2 | [urban/1552](uses_z/02_urban_1552.jpg) | 62.0 | 59.1 | 61.0 | 60.7 | 54.9 | 72.5 | 78.6 | 4.1 | 6.6 | 29.3 |
| 3 | [urban/1933](uses_z/03_urban_1933.jpg) | 56.0 | 48.8 | 47.2 | 46.2 | 16.7 | 45.6 | 76.7 | 1.7 | 6.3 | 14.7 |
| 4 | [urban/1394](uses_z/04_urban_1394.jpg) | 73.1 | 72.0 | 72.8 | 73.8 | 63.8 | 89.8 | 88.9 | 11.4 | 5.0 | 26.5 |
| 5 | [urban/1966](uses_z/05_urban_1966.jpg) | 53.5 | 58.6 | 58.6 | 58.5 | 58.6 | 66.5 | 76.0 | 12.0 | 4.9 | 34.6 |
| 6 | [rural/2988](uses_z/06_rural_2988.jpg) | 53.1 | 53.5 | 56.7 | 55.4 | 68.6 | 56.5 | 89.8 | 1.1 | 4.7 | 22.5 |

**1. urban/1827**

![urban/1827](uses_z/01_urban_1827.jpg)

**2. urban/1552**

![urban/1552](uses_z/02_urban_1552.jpg)

**3. urban/1933**

![urban/1933](uses_z/03_urban_1933.jpg)

**4. urban/1394**

![urban/1394](uses_z/04_urban_1394.jpg)

**5. urban/1966**

![urban/1966](uses_z/05_urban_1966.jpg)

**6. rural/2988**

![rural/2988](uses_z/06_rural_2988.jpg)

## random

A seeded random sample of the scored images (not picked by score).

| # | Image | K=0 | K=1 | K=2 | K=4 | K=4 z reset | K=4 IoU | K=4 clDice | K=4 BIoU | z flip % | Road % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [urban/2378](random/01_urban_2378.jpg) | 1.5 | 56.0 | 57.8 | 57.1 | 47.3 | 58.3 | 93.3 | 0.0 | 1.2 | 4.1 |
| 2 | [urban/3569](random/02_urban_3569.jpg) | 64.4 | 60.9 | 62.5 | 63.0 | 62.6 | 68.3 | 78.1 | 27.3 | 0.1 | 1.8 |
| 3 | [rural/2576](random/03_rural_2576.jpg) | 52.9 | 60.0 | 59.2 | 58.4 | 57.2 | 61.2 | 73.7 | 28.3 | 0.3 | 4.7 |
| 4 | [urban/1629](random/04_urban_1629.jpg) | 48.5 | 58.6 | 60.9 | 61.4 | 49.3 | 63.6 | 88.8 | 15.1 | 1.2 | 2.9 |
| 5 | [urban/4160](random/05_urban_4160.jpg) | 27.2 | 34.4 | 35.7 | 36.0 | 33.2 | 29.3 | 68.2 | 4.3 | 0.7 | 3.2 |
| 6 | [urban/3982](random/06_urban_3982.jpg) | 75.3 | 86.3 | 86.2 | 85.5 | 83.1 | 97.2 | 99.8 | 34.8 | 0.2 | 14.5 |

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
