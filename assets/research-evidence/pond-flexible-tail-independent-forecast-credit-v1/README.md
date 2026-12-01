# Forecast, action preference and PPO credit at the six independent forks

Each state is the original complete 2.40 s fork. Actor and critic are the one-step checkpoint. P is the probability among all 15 actions. Forecast values here are decoded policy inputs (clipped to ±80 mm). Held keeps the request for 24 s. Pulse keeps it for 0.8 s then requests zero turn rate at the same speed. Native held and pulse columns test those same command sequences. All clearance columns are minimum protective bounds in mm. A negative native value includes the rejected substep and does not measure penetration.

Greedy 24 s and 120 s are separate closed-loop continuations. R19 and Rfull are discounted earned approach rewards. Sample R and sample A are means over 16 paired stochastic 19.2 s continuations after the forced request. A is raw first-action GAE using the frozen state critic, gamma 0.994, lambda 0.98, a continuing endpoint bootstrap, and zero value at a physical stop. These held-out estimates were never sent to an optimizer.

## 72 mm approach_cw

| Speed, rate | P (%) | Held forecast / native | Pulse forecast / native | Greedy 24 s / 120 s | R19 / Rfull | Sample R / A |
|---|---:|---|---|---|---|---|
| 8, −8 | 18.88 | 30.89 / 27.85 | -56.13 / -8.28 | 22.93 / 22.93 | 3.07 / 18.05 | 3.37 / 7.59 |
| 8, +8 | 0.62 | -19.18 / -7.51 | -67.45 / -8.26 | 9.84 / 9.84 | 3.04 / 20.62 | 2.63 / 5.55 |
| 12, −8 | 46.68 | 27.52 / 22.88 | -74.59 / -8.29 | 22.82 / 22.82 | 3.07 / 18.26 | 3.41 / 7.63 |
| 12, +8 | 0.72 | -32.04 / -7.71 | -80.00 / -8.26 | 9.51 / 9.51 | 3.04 / 20.21 | 2.95 / 6.52 |

## 72 mm approach_ccw

| Speed, rate | P (%) | Held forecast / native | Pulse forecast / native | Greedy 24 s / 120 s | R19 / Rfull | Sample R / A |
|---|---:|---|---|---|---|---|
| 8, −8 | 2.50 | -75.62 / -8.02 | -48.19 / -7.38 | 23.58 / 23.58 | 4.19 / 27.61 | 3.11 / 1.44 |
| 8, +8 | 20.61 | 60.00 / 44.16 | -27.50 / -6.70 | 40.53 / 0.00001457 | 3.06 / 22.55 | 3.01 / 2.35 |
| 12, −8 | 2.78 | -79.19 / -7.99 | -65.78 / -7.38 | 18.36 / 18.36 | 4.20 / 23.87 | 3.22 / 1.06 |
| 12, +8 | 20.22 | 60.00 / 40.26 | -47.05 / -6.70 | 40.46 / 40.46 | 3.06 / 24.30 | 3.08 / 2.51 |

## 75 mm approach_cw

| Speed, rate | P (%) | Held forecast / native | Pulse forecast / native | Greedy 24 s / 120 s | R19 / Rfull | Sample R / A |
|---|---:|---|---|---|---|---|
| 8, −8 | 19.50 | 63.00 / 63.00 | -25.18 / -7.57 | 63.00 / 47.46 | 3.68 / 17.91 | 3.63 / 0.59 |
| 8, +8 | 0.16 | -68.41 / -6.68 | -54.98 / -7.14 | 56.60 / 56.60 | 3.08 / 17.33 | 3.08 / -0.09 |
| 12, −8 | 53.34 | 63.00 / 63.00 | -52.40 / -7.58 | 63.00 / 47.02 | 3.68 / 17.16 | 3.63 / 0.52 |
| 12, +8 | 0.19 | -77.75 / -6.71 | -74.87 / -7.14 | 56.35 / 56.35 | 3.08 / 17.33 | 3.08 / -0.06 |

## 75 mm approach_ccw

| Speed, rate | P (%) | Held forecast / native | Pulse forecast / native | Greedy 24 s / 120 s | R19 / Rfull | Sample R / A |
|---|---:|---|---|---|---|---|
| 8, −8 | 3.68 | -76.60 / -6.45 | -66.11 / -6.19 | 17.29 / 16.15 | 4.24 / 21.79 | 2.33 / -4.54 |
| 8, +8 | 17.60 | 42.44 / 37.73 | -51.32 / -5.83 | 34.24 / 34.24 | 4.26 / 26.68 | 4.02 / 4.73 |
| 12, −8 | 4.63 | -80.00 / -6.45 | -78.69 / -6.19 | 12.06 / 12.06 | 3.66 / 24.44 | 2.73 / -2.94 |
| 12, +8 | 17.23 | 36.70 / 34.12 | -67.37 / -5.85 | 34.32 / 34.32 | 4.26 / 25.38 | 4.06 / 4.07 |

## 80 mm approach_cw

| Speed, rate | P (%) | Held forecast / native | Pulse forecast / native | Greedy 24 s / 120 s | R19 / Rfull | Sample R / A |
|---|---:|---|---|---|---|---|
| 8, −8 | 19.10 | 2.00 / 0.0007160 | -50.94 / -5.81 | 0.002052 / 0.001980 | 3.60 / 20.21 | 3.56 / 8.84 |
| 8, +8 | 0.86 | -68.87 / -7.22 | -61.49 / -6.02 | -7.55 / -7.55 | 3.59 / -0.60 | 1.29 / -1.54 |
| 12, −8 | 41.50 | 0.05 / 0.00001637 | -71.32 / -5.81 | 0.00001637 / 0.00001637 | 3.60 / 19.39 | 3.56 / 8.56 |
| 12, +8 | 0.88 | -79.09 / -7.12 | -77.97 / -6.01 | -7.57 / -7.57 | 3.59 / -0.60 | 1.52 / -1.00 |

## 80 mm approach_ccw

| Speed, rate | P (%) | Held forecast / native | Pulse forecast / native | Greedy 24 s / 120 s | R19 / Rfull | Sample R / A |
|---|---:|---|---|---|---|---|
| 8, −8 | 2.21 | -68.98 / -6.70 | -73.10 / -6.22 | 15.17 / 15.17 | 3.68 / 20.34 | 3.16 / 1.11 |
| 8, +8 | 19.22 | 68.00 / 49.16 | -61.71 / -5.93 | 46.30 / 0.001165 | 3.10 / 20.09 | 3.06 / 3.37 |
| 12, −8 | 2.53 | -71.45 / -6.66 | -80.00 / -6.22 | 13.03 / 13.03 | 3.69 / 21.10 | 2.82 / 0.01 |
| 12, +8 | 22.59 | 48.30 / 44.37 | -80.00 / -5.93 | 45.55 / 0.0007986 | 3.11 / 19.97 | 3.41 / 4.65 |

Full unrounded values, paired uncertainty estimates and all sampled results are in [results.json](results.json). Each fork directory includes predictions and probabilities for all 15 actions and per-request reward components.
