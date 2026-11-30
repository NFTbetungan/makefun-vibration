# makefun-vibration

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/NFTbetungan/makefun-vibration/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/NFTbetungan/makefun-vibration/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Vibration trend classification and onset estimation in Python 3.13, standard library only. One program, `main.py`, reads an irregularly sampled vibration series and reports its underlying trend (`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`) and the estimated start of any change. All fitting is done in log10 of the amplitudes, with floor detection, glitch flagging, single- and two-changepoint searches, and onset refinement by line extrapolation.

## Run it

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Every `.in` file (one UTF-8 JSON line with `timestamps` and `values`) produces a matching `.out` file with exactly the keys `label` and `onset_time`. Deterministic: two runs write identical bytes. A 30,000-reading case runs in ~0.4 s (limit 1.2 s per case). Against the kit's 8 public examples, using the kit's own checker: **8/8 pass** (dev-1 `sustained_rise` 41.37 vs ref 42.09, dev-4 `step_stable` 74.03 vs ref 74.09, dev-6 `step_stable` 50.07 vs ref 50.99, dev-7 `spike_recovery` 38.99 vs ref 38.99, others `no_change` / `insufficient_data`).

---

Entered on [make.fun](https://make.fun/?ref=dhk1zwt1&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards
