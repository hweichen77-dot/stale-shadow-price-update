# Second evaluation protocol (Nov 25 2026, before any file posted after September 1 2025 is downloaded)

## What is already known
- September 2024 to August 2025 was scored once under experiments/v4/LOCK.json. Later additions and critiques, listed in pgai_v4/added_checks_declared.md, saw that year many times. It is now development data for everything in this file.
- From later dates only column names and node names were read, one file per report on five dates. No price or shadow price value was read. Files posted on September 1 2025 up to the end of the first download were on disk and in the first panel, and no score used them.
- Raw live files from late November 2026 were saved on Nov 23 2026 (experiments/ercot_live_raw). They lie outside periods A, B and C and their outcomes were not looked at.
- Public rule documents and market comments about 2026 were read.

## Data
- Same two reports, same archive, same parser (locked experiments/v4/data.py). Files posted August 22 2025 to November 2 2026 go to a new folder. August 22 to September 1 2025 is warm-up.
- Period A: September 2 to December 4 2025, 94 days, old market design.
- Period B: December 5 2025 to August 27 2026, 266 days, after real-time co-optimization.
- Period C: August 28 to October 31 2026, 65 days, after the rule (NPRR1290) that adjusts bus prices above the value of lost load before settlement point prices are formed.
- Days near a boundary fit on whatever the trailing 168 hours hold. No day is dropped. Days with fewer than 500 fit rows or an empty set are skipped by the locked code, and the count is reported.

## Run 1, locked code, no edits
experiments/v4/run_confirm.py with --folder, --start, --end and --name, once for each period, all four monitored sets. Names ext_a, ext_b, ext_c.

## Run 2, extra.py, 60 pairs
Imports the locked core. Same monitored set, window, folds, calibration and scoring as the locked code.
- X1 noprice: ridge to the change since the anchor, same penalties and 17 candidates, on the posted shadow prices of the set at the anchor, their mean over the twelve runs up to the anchor, label age, and two daily harmonics.
- X2 inverse_fair: the level inverse of the locked code passed through the same 17 candidates.
- X3 shiftmap: least-squares relative shift factors of every pair that bound in the window, then the price change since the anchor is inverted with a diagonal prior from the mean squared past changes, noise from the fit residual (floor 0.05), six prior scales 0.1 to 10000 chosen per pair by leave-one-day-out squared error, then the same 17 candidates.
- X4 limits, groups by absolute estimate and floor grid in all four cells: neither, cut only, projection only, both (= update).
- X5 fast: update with the previous run as anchor, compared with previous-run labels.
- X6 binding: an estimate above 1 dollar counts as binding. Precision, recall, F1. Starts (zero at the anchor, positive now) found, share of start calls that are true, releases (positive at the anchor, zero now) found. Share of runs where the largest estimate is the largest label, among runs with a positive label in the set, with an all-zero estimate counted as wrong.
- X7 coverage in the three estimate groups, on the common set where the last posted value is above 1 dollar, misses below and above, and with cross-fitted choices (settings for a held-out day chosen on the other days).
- X8 whole-market absolute error: every pair outside the set keeps its last posted value under both methods.
- X9 gain by pair: median over pairs with at least 500 scored runs, share of those improved, total gain without the ten pairs with the largest total gain.
- X10 fit of the price map: weekly shift factors, next-day relative prices, all runs and runs whose binding pairs all bound in the window, for levels and for changes. Share of such runs. Rank at 99% of variance and the largest shift factor of the 20 costliest pairs, for the 12 prices and for all nodes. Share of runs with more than 12 binding pairs.

## Tests, period B
- Primary: update against last, 60 pairs, interval score, two-sided 5%, from run 1.
- Secondary, Holm over five, from run 2: update against noprice, inverse_fair, shiftmap, the neither cell, raw. No direction is claimed in advance for shiftmap and raw.
- Same bootstrap as before: circular blocks of 7 days, 20,000 draws, seed 4242, percentile interval.
- Periods A and C, the other sets and every other quantity are descriptive. Intervals without p-values.

## Rules
- Run 1 and run 2 are made once for each period. The scripts refuse to run if a locked file changed or if results exist.
- If the primary test on B fails, the abstract says so.
- A technical error is logged here with its text and fixed only before any result file of that period exists, and the lock and timestamp are renewed.
- Update, last, inverse, raw and unbounded from run 2 must equal run 1 on every run to 1e-6 relative. Otherwise run 2 is not used until the cause is known.
- Everything specified here is reported, in the paper or in the release.

## Log
- Nov 25 2026 19:12 UTC: first lock and timestamp (superseded_lock/). Its note wrongly said no later file was on disk, because of the November 2026 live files. Protocol text corrected and lock renewed before any download. No code changed.
- Nov 25 2026 12:15 PST, before any result file exists: the archive answers HTTP 400 ("Your request could not be processed. The request may be malformed or the URL does not exist.") for one price document, 1227584396, LMPSROSNODENP6788_20260516_183519, and for every batch that holds it. fetch_archive.py now splits a batch that gets a 400 and skips and records a single document that cannot be served. That run has no prices and is not scored. Nothing else changed. Lock and timestamp renewed. Months finished before this point were fetched by the earlier script and are kept.
