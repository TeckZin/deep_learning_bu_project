# C (SPADE + T2 + imglr3) s0 EMA: is the U-Net in the loop?

Made by `project_a/cli/diag/spade_panels.py` from `fdzeolla-attempt11-k2b-t2-unetmid-spade-imglr3-e80/refiner_ema` (fold 0). Same frozen weights, three ways: plain (the U-Net sees the current loop state), state frozen at step 1 (U-Net output fixed at its step-1 value), SPADE off (no conditioning). Inference-time ablation: it shows the trained model relies on the state, not that training without it would be worse.

Rows: H0 | plain | state frozen | SPADE off (K=1, K=2, K=4 errors and K=4 probability) | last row: how much the U-Net output E changes from step 1 (plain), and where the K=4 probability differs from plain. Colors: white hit, red false road, blue missed, gray no-data.

| Tile | H0 | Plain K1 → K4 | State frozen K4 | SPADE off K4 | U-Net change K4 (% of E1) |
|---|---|---|---|---|---|
| [rural/302](01_rural_302.jpg) | 52.6 | 50.5 → 56.0 | 45.0 | 54.1 | 31.1 |
| [rural/418](02_rural_418.jpg) | 42.5 | 54.6 → 57.5 | 53.4 | 51.2 | 36.4 |
| [urban/2064](03_urban_2064.jpg) | 52.2 | 68.8 → 71.4 | 68.3 | 65.7 | 33.2 |
| [rural/63](04_rural_63.jpg) | 57.5 | 75.6 → 78.5 | 71.8 | 70.4 | 32.0 |
| [urban/3520](05_urban_3520.jpg) | 34.3 | 58.1 → 59.8 | 56.1 | 52.0 | 33.9 |

## rural/302

![rural/302](01_rural_302.jpg)

## rural/418

![rural/418](02_rural_418.jpg)

## urban/2064

![urban/2064](03_urban_2064.jpg)

## rural/63

![rural/63](04_rural_63.jpg)

## urban/3520

![urban/3520](05_urban_3520.jpg)
