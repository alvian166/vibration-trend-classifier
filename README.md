[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/alvian166/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/alvian166/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

An entry for the make.fun bounty **"Vibration Trend Classification and
Onset Estimation"** (u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

`main.py` (Python 3, standard library only) reads each `.in` file in
`MAKEFUN_INPUT_DIR` — one JSON object with `timestamps` and `values` —
classifies the series into one of `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, or `insufficient_data`, and writes
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR`. It is fully deterministic and handles a
30,000-point series in well under the 1.2 s per-case cap.

## Approach

All statistics are robust (medians and MAD), computed on log-values so
multiplicative changes are comparable at any scale.

1. **Floor/active split.** Inactive periods log a tight cluster of low
   "floor" readings. The detector finds the largest multiplicative gap
   in the sorted values and accepts it as the floor boundary only when
   the low side is tight and clearly separated; a median-relative
   fallback covers weaker floors. Rules A and B (too few active
   readings, or an active span under 14 days) are applied first, on the
   active series only.
2. **Spike search.** A scan over split pairs on winsorised prefix means
   proposes elevated runs; each candidate is verified with medians: the
   elevation must clear the local noise (MAD-scaled), most of the run
   must sit well above the earlier baseline, and the series must recover
   most of the way afterwards. The brief's confirmation counts and
   spans (readings and days before/after the onset) are enforced, and
   restart transients are rejected.
3. **Level shifts.** A prefix-mean scan proposes level splits, verified
   the same way. A confirmed split is a `step_stable` unless the post
   segment keeps rising — decided by time-based quarter medians, an
   endpoint comparison past the transition readings, and a slope
   t-test, with a flat-then-linear hinge model as tie-breaker. A hinge
   fit also catches gradual rises that no single level split confirms.
   A strong level shift that clearly precedes a spike wins over it;
   when the two start together, the spike is the change.
4. **Rule C tail check.** If nothing is confirmed, a clear upward
   departure confined to the last few readings — measured against the
   local stretch just before the tail — is `insufficient_data`, with
   the brief's exceptions (a lone glitch, a return to an earlier
   regime, a restart transient) classified as `no_change`. Downward
   departures are not a listed change and stay `no_change`.

Onsets are reported as the midpoint of the two active readings that
bracket the change; spike and step onsets are walked back over the
already-elevated readings so finite ramps and spike lead-ins start
where the transition actually begins, and rise onsets use the last
crossing of the rolling median through a level just above the earlier
baseline, corrected for the estimator's lag on slow rises.

## Development results

All 8 development cases from the bounty kit pass the official checker:
the three change onsets land inside their accepted windows (the two
step onsets within 0.17 days of the reference values), and the
no-change and insufficient-data cases match exactly. A broader
self-built suite of hand-made and randomised series covering every
label and rule (ramps, steps across inactive gaps, overshoots,
restart transients, downward steps, sparse bursts) was used during
development to keep the detector honest beyond the dev set.
