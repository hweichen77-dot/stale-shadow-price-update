# PGAI4E confirmation protocol (written Nov 23 2026, before any unseen label or price is read)

## Data
- Development: ERCOT January, April, June and August 2024, seen many times. Every design choice below was made on these months.
- Confirmation: September 1 2024 to August 31 2025, 365 days, from ERCOT's public archive (NP6-788-CD prices, NP6-86-CD shadow prices). August 22 to 31 2024 (seen) is used only as warm-up for fitting.
- Unit of time: one dispatch (SCED) run. Prices and labels are joined on the SCED timestamp.
- A label is available from the posting time of the file that contains it. A run in an hour with no file counts as zero and posted at H+1:05 if all its nodal prices are equal, otherwise its label is unknown and it is left out of fitting and scoring.

## Task
- Estimate the shadow price of each monitored constraint and contingency pair at each run, using prices up to and including that run and labels already posted.
- Monitored set: chosen at local midnight from the trailing 7 days of posted labels, all pairs with at least 6 binding runs, at most 60, by count.
- Cap: largest published maximum shadow price of the pair in that window.
- Nodes: every settlement point with complete prices in the window, exact duplicates dropped. A missing price later is replaced by the change of the reference.

## Method (update)
- Anchor: last posted values. Features: change since that posting in every nodal price relative to HB_BUSAVG, clipped to the fitting range.
- Ridge to the change in shadow prices, 15 penalties from 1e-3 to 1e4 times the sample size, chosen per pair by leave-one-day-out.
- Estimate: anchor plus w times the predicted change, projected to [0, cap], values under a floor set to zero, with w in {0, 0.25, 0.5, 0.75, 1} and floor in {0, 1, 5, 20}, chosen per pair by held-out absolute error. w = 0 is the last posted value.
- 90% intervals: split by the size of the estimate (up to 1, 1 to 50, above 50 $/MW), with the held-out absolute errors of the window, at least 50 errors per group or the errors of all pairs in that group. Intersected with [0, cap]. The same calibration is used for every method.

## Baselines and controls
last posted values; zero; same method with 12 zone and hub prices; same method without the sign and cap limits; same method with raw price changes (system lambda not canceled); same method fed only prices up to the last posting (stale); static inverse from price levels; bounded least squares on the fitted forward map; extra trees on the same features. Bound: labels 5 minutes old.

## Tests
- Primary: 60 pairs, mean interval score over all runs and monitored pairs with known labels, update against last posted values, relative gain, two-sided 5%.
- Secondary (Holm over four): update against unbounded, 12 prices, stale, raw.
- Inference: circular moving-block bootstrap over days, blocks of 7 days, 20,000 draws, seed 4242, percentile interval.
- Descriptive, no tests: 20 pairs, 60 and 20 elements, absolute error, binding runs, months, coverage, all other methods, share of shadow-price mass monitored, equal-price check.

## Rules
- One run. The script refuses to run if a locked file changed or if results exist.
- If the primary test fails, the paper says so.
- If the run stops on a technical error, the fix is logged here with the error text before any result file exists, and the lock is renewed.
- The development estimate of coverage on runs with an active estimate is 0.85 to 0.86 for the update method against a target of 0.90. The paper reports the confirmed value whatever it is.
- Anything added after the run is marked as added later.

## Development record
About 40 variants were scored on the development months across five rounds (experiments/v4_dev_diagnostics and experiments/v4/dev_history). An ablation in the first round scored intervals whose lower end exceeded the upper end and was wrong. Pooled calibration was replaced by calibration split by estimate size because pooled intervals covered 17% to 59% of binding labels. That change cut the apparent gain of the earlier update method and improved the baseline most.
