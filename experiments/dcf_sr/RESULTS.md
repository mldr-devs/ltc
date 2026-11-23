# Does symbolic regression recover DCF?

```bash
make train csv split dcf-sr CFG_DIR=experiments/dcf_sr OUT=out/dcf_sr
```

10 DCF stations (`--n_drl 0`), 50k mini-slots, window 10. SR is fit to the raw TX/CS/IDLE
actions of agents 0-4 and scored on agents 5-9 (`ltc.symbolic.dcf_compare`).
Per-run reports: `out/dcf_sr/<exp>.dcf_sr.eval.md`.

Target, in observation space:
R1 buffer empty → IDLE; R2 channel ≠ 0 → CS; R3 channel idle → TX with 2/(W_r+1) (hidden backoff).

## What SR found

| rule | recovered? |
|---|---|
| R2 carrier sense | yes, every equation from complexity 7: P(TX \| ch≠0) ≤ 0.004 (`busy²` in saturated, `1/(busy+0.015)` in mid) |
| R3 TX probability | as a constant p (0.08 saturated, 0.12 mid): p-persistent CSMA, not binary exponential backoff |
| R1 buffer gating | mid only: short equations use "previous action was CS" as a proxy; `buffer_occupancy_pct_9` enters from complexity 12 (P(IDLE \| empty) = 1.00) |

Retry dependence appears only from complexity 11 in mid, through the lagged `status_retry_counter_2`, and
falls to P(TX)=0 for retry ≥ 4, which the DCF data barely covers.

Complexity-7 equations (simplex outputs 0, 1):

- saturated: `-0.128·busy² - 0.373`, `0.806 + 0.060·busy`
- mid: `-0.497 + 0.00288/(busy + 0.015)`, `-1.859 + 0.997·exp(action_cs_9)`

## Offline (held-out agents)

| | saturated NLL | mid NLL |
|---|---|---|
| rule model (R1–R3, per-retry rate) | 0.0043 | 0.0076 |
| SR, complexity 7 | 0.0054 | 0.0264 |
| SR, selected by train NLL (9 / 20) | 0.0051 | 0.0105 |

Accuracy is uninformative (≥ 0.995 everywhere: CS/IDLE dominate).

## Closed loop: SR replaces every DCF station

| | thr | Jain | collisions |
|---|---|---|---|
| saturated DCF | 0.670 | 0.650 | 0.316 |
| saturated SR cap 7 | 0.700 | 0.901 | 0.290 |
| saturated SR cap 9 (selected) | 0.600 | 0.887 | 0.380 |
| mid DCF | 0.476 | 0.958 | 0.014 |
| mid SR cap 7 | 0.496 | 0.974 | 0.080 |
| mid SR cap 20 (selected) | 0.338 | 0.665 | 0.032 |
| mid SR caps 5 / 9 / 12 / 14 / 28 | 0.03 / 0.01 / 0.15 / 0.20 / 0.24 | | |

The NLL-selected mid equation stalls in closed loop: P(TX | idle channel) drops from 0.113 offline to
0.004, buffers fill (~0.4–0.97), retry counters grow into the region where the fit extrapolates to zero.

## Conclusion

SR recovers DCF's deterministic structure (defer on busy channel; idle with nothing to send) and
replaces the hidden backoff with its mean, i.e. p-persistent CSMA. At complexity 7 this matches
DCF throughput and is fairer (no BEB capture effect). It does not recover binary exponential backoff.
Picking the equation by offline fit is unreliable; the closed-loop replay is needed (cf. `sr_select`).
