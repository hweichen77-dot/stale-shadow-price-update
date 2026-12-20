# Clean-room check of the locked v4 run (pair unit, 60 pairs)

## 1. What was done and how independent it is

clean_v1.py was written from PROTOCOL.md, LOCK.json and the raw zips. The 38 ambiguities were written to ambiguities_v1.txt before any pickle or source file was opened. clean_v1.sha holds the hashes of the code, the output and that list. confirm_pair60.pkl was loaded after the list was saved, then data.py, core.py, run_confirm.py, stats.py and run_dev.py were read. clean_v2.py is the same code with 16 named switches. With every switch off it returns clean_v1 (largest score gap 1e-8). With every switch on it returns the locked run.

Limits on independence. The task brief itself supplied details that PROTOCOL.md does not contain (the names of the 12 prices, standardization, the unpenalized intercept). I also knew the headline gain from session notes. Neither affects the match test, but it means "the protocol alone is enough" is a weaker statement than it looks. One of the hints (fit-window mean and sd) is not what the locked code does inside the folds.

Nothing in experiments/v4 changed. All files outside archive_raw and confirm_panel.pkl hash the same before and after, and no file there is newer than the start of this work. The five hashes in LOCK.json match the files.

## 2. Result of the protocol-only reading (24 days, no tuning)

Runs, set size and node count matched the locked run on all 24 days. Scores are means over runs of the per-run mean over pairs.

| method | locked | protocol-only | difference | largest day difference |
|---|---|---|---|---|
| last | 104.307 | 104.334 | +0.03% | 1.2% |
| update | 65.406 | 68.694 | +5.0% | 58% |
| unbounded | 99.321 | 87.340 | -12.1% | 66% |
| raw | 65.094 | 66.965 | +2.9% | 59% |
| twelve | 98.190 | 94.691 | -3.6% | 61% |
| stale | 104.750 | 105.662 | +0.9% | 7.5% |
| inverse | 123.628 | 124.142 | +0.4% | 147% |

Gain of update over last is 34.2% protocol-only against 37.3% locked. Over unbounded it is 21.4% against 34.2%. Over twelve 27.5% against 33.4%. Over stale 35.0% against 37.6%. Over raw -2.6% against -0.5%. The primary conclusion survives any reading. The unbounded number does not (section 6.1).

## 3. Match after setting the named choices

| | runs / size / nodes | last | update | unbounded | raw | twelve | stale | inverse |
|---|---|---|---|---|---|---|---|---|
| 24 days, largest relative score gap | all equal | 0 | 6e-12 | 1e-11 | 2e-11 | 2e-12 | 2e-16 | 8e-12 |
| 365 days, largest relative score gap | all equal | 0 | 1.2e-10 | 8e-11 | 2e-11 | 3e-12 | 1e-13 | 3e-11 |
| 365 days, largest coverage gap per run | | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

The independent code gives a year gain of update over last of 38.16677%. The locked result is 38.16677%. The bootstrap rerun from the pickle gives [33.436, 42.849], the same to the digits shown.

Residual that took work. After 15 switches one day (2024-12-20, update and raw) still differed by 4.8e-5. Pair LASPUL_RAYMND1_1 | SN_SAJO5 has two candidates with the same mean absolute error (0.36654930301532374 and 0.3665493030153238). The locked code averages over axis 0 of a matrix and breaks the tie by the last bit. One pair on one of 24 days for update, the same pair for raw. Named switch matrix_mean_rounding.

## 4. Which choice moved what (24 days, one choice switched off)

Pooled score, then gain of update over last. Choices not listed moved no pooled score by more than 0.01%.

| switched off | update | gain vs last | note |
|---|---|---|---|
| all matched | 65.406 | 37.29 | |
| fold_clip | 69.344 | 33.52 | largest. Held-out day features are clipped to the training days' min and max before predicting. |
| fold_standardize | 65.375 | 37.32 | raw 65.09 to 68.14, twelve 98.19 to 95.24, so the raw comparison flips from -0.5% to +4.1% |
| last_value_not_floored | 65.401 | 37.30 | raw 65.09 to 64.96 |
| window_168h | 65.414 | 37.30 | last 104.307 to 104.334 |
| fall_back_post_second | 65.400 | 37.30 | Nov 5 window only |
| signed_bins | 65.406 | 37.29 | unbounded 99.32 to 89.38 |
| unbounded_no_floor | 65.406 | 37.29 | unbounded 99.32 to 94.12 |
| stale_anchor_to_anchor | 65.406 | 37.29 | stale 104.75 to 105.25 |
| inverse_raw_levels_no_floor | 65.406 | 37.29 | inverse 123.63 to 123.39 |

Prefix availability, tie order, float32, pooled-under-50, half-width cap, node rows move nothing at 24 days (float32 at most 6e-6 relative on unbounded, 5e-8 of a score on update). Waterfall in waterfall_15.csv, pooled drops in drops.csv.

## 5. Protocol ambiguities, and the choice in the locked code

Each right-hand column is a sentence the method section needs. Ambiguity codes follow ambiguities_v1.txt. "Same" means my reading was the locked one.

| code | protocol says | locked code |
|---|---|---|
| A01 window | trailing 7 days of posted labels | 168 hours before the first run of the day (UTC clock), up to the last run whose label is posted at that first run. Median run time is seconds after midnight, so the start cuts runs of day D-7 on 154 days (one run on 147 of them, 12 or 13 on the seven fall DST days, 232 rows in all). The end stops about 65 minutes before midnight. |
| A02 refit | "chosen at local midnight" | Same. One fit per local day, at the day's first run. |
| A03 anchors before window | silent | Same. 12 to 16 fit rows per day use an anchor label posted before the window. |
| A04 run in a file hour, absent from the file | silent | Same. Zero, posted with the file, no equal-price check. All 580 such runs in the year have exactly equal prices. |
| A05 equal prices | "equal" | max minus min below 0.005, in float32. Any file-hour run is not checked. |
| A06 last known run | silent | Last known run inside the prefix of runs whose running-maximum posting time is at or before t. |
| A07 posted at t | silent | Same, inclusive. No exact ties in the year. |
| A08 A09 binding, pair key | silent | Same. ShadowPrice > 0, pair is ConstraintName plus ContingencyName, station direction and limit ignored. |
| A10 ties at 60 | "by count" | Stable sort on the name list ordered by "constraint\|contingency". |
| A11 A12 nodes | "complete prices in the window", "exact duplicates dropped" | Rows are the posted window rows, not through midnight. Duplicates by float32 columns, first in name order kept. |
| A13 reference as a feature | silent | HB_BUSAVG is excluded from relative sets and included in raw and inverse. It is added back if it was dropped as a duplicate (never happened in the year). |
| A14 missing price | replaced by the change of the reference | Same for changes. Price levels (inverse) are filled with the reference level. |
| A15 clipping | "fitting range" | Test days use the window range. Held-out days use the training days' range. Not stated. |
| A16 standardization | silent | Mean and sd of the training days in each fold, and of the window for the final model. sd below 1e-9 becomes 1. |
| A17 penalty scale | "times the sample size" | Number of training rows in the fold, number of window rows in the final fit. |
| A18 A19 penalty criterion | "chosen per pair by leave-one-day-out" | Pooled squared error of the predicted change, then w and floor chosen by mean absolute error on the same predictions. Not joint. |
| A20 A21 w and floor | w in 0 to 1, floor in 0, 1, 5, 20 | w = 0 is one candidate, the last value with no floor and no cap. 17 candidates. Strictly better wins, ties to the earlier one. Value < floor set to zero. |
| A22 A23 last value and unbounded | silent | Last value is not capped. Unbounded has no floor grid at all and intervals not intersected. The floor grid is missing from the protocol's description of the control. |
| A24 quantile | "90%" | Order statistic ceil(0.9 (n+1)), same. |
| A25 edges | "up to 1, 1 to 50, above 50" | Signed estimate, not its size. A negative estimate falls in the "up to 1" group. Only unbounded has negatives. |
| A26 A28 | held-out errors | Same predictions select penalty, w, floor and set the width. Last value uses plain window errors. |
| A27 fewer than 50 | "errors of all pairs in that group" | Pooled over all pairs. If the pool is also under 50 the half-width is the cap. Never reached in 365 days for update and last. Pooled width used for 22.2% of cells with estimate 1 to 50 and 15.4% above 50 (update). |
| A29 stale | "prices up to the last posting" | Price change between the previous anchor and the anchor. It stops at the last posted run, not at the posting time. |
| A30 inverse | "static inverse from price levels" | Raw price levels including HB_BUSAVG, estimate clipped to [0, cap], no blending, no floor. |
| A31 cap | "largest published maximum shadow price of the pair in that window" | All window rows of the pair, binding or not, including the unknown run. |
| A34 score | "mean over all runs and monitored pairs" | Mean over pairs inside a run, then mean over runs. Not pair weighted (38.17 vs 38.06 for the primary). |
| A36 DST | silent | File times that are ambiguous take standard time. US/Central label, UTC arithmetic. |
| A32 A33 A35 A37 A38 | silent | Same as my reading (score formula, raw includes HB_BUSAVG, twelve relative to the reference, zeros for runs missing from a posted file, unmonitored pairs unscored). |
| twelve | "12 zone and hub prices" | Excludes HB_NORTH, HB_HUBAVG and the reference. Relative to the reference. Names not in the protocol. |
| bound5 | "labels 5 minutes old" | The previous SCED run. Median age 5.0 minutes, range 0.25 to 18.5 (3.2% of runs are under 200 s after the previous one). |

## 6. Audit of the locked code

### 6.1 Update against unbounded is a compound contrast (severity: high for that claim)
The unbounded method differs from update in four things, not one, and one is a code error. No estimate clipping. No floor grid. No interval intersection with [0, cap]. Group by signed estimate. The last one contradicts the protocol, which splits by the size of the estimate. 329,740 of 6,129,897 cells have an estimate below -1 and 28,952 below -50, and the code gives them the width learned from the "up to 1" group, which is mostly near-zero estimates. The half-width cap also applies but never changes anything.

| variant of unbounded, all 365 days | gain of update | 95% interval |
|---|---|---|
| locked | 33.4 | [31.6, 35.2] |
| magnitude groups | 25.6 | [23.9, 27.4] |
| + floor grid on magnitude | 19.9 | [18.5, 21.4] |
| locked estimates, interval cut to [0, cap] only | 8.5 | [6.6, 10.6] |
| locked estimates clipped, no floor, cut | 7.2 | [5.4, 9.3] |
| magnitude groups, floor grid, interval cut, no estimate projection | 2.1 | [0.6, 3.6] |

Read in sequence, signed groups cost 7.8 points, the missing floor grid 5.7, the missing interval intersection 17.8, and 2.1 remain for projecting the estimate (the split depends on the order). Cutting the locked unbounded intervals to [0, cap] and changing nothing else already closes the gap to 8.5. The paper may not say projection to the physical limits gives a third of the score. The secondary p-value stands as a test of the bundled method.

### 6.2 Selection and calibration share errors (severity: medium, affects coverage claims)
Penalty, w and floor are chosen on the held-out predictions, then the quantiles come from those same errors. The window coverage on update cells with estimate above 1 is 0.892 and 0.899 (groups 1 and 2). In the test year it is 0.839 and 0.848. For last it is 0.895 and 0.913 in window against 0.868 and 0.885, so part of the drop is nonstationarity. Choosing the settings on the other days only lifts update coverage on estimates above 1 from 0.844 to 0.860 and on binding labels from 0.788 to 0.796. Target 0.90. Gain of update over last is 38.8 with cross-fitted calibration, so the primary is not inflated by this.

The 0.981 overall coverage is the share of zero labels (94.4% of the 6.13 million cells are zero, the group at estimate 1 or less covers 0.99). Never quote 98% as calibration.

### 6.3 Label leakage (severity: none found)
Corrupting every label posted after a cut, every cap posted after it and every price after it changes no estimate and no width at earlier runs. Seven days (2024-11-03, 11-04, 2025-02-06, 03-09, 03-12, 05-10, 06-20), four cuts each, all methods, largest change 0. The control shows the test has power, later runs change by up to 800. Against true posting times the locked anchor is never newer than the label actually posted, 0 of 107,158 runs, and no file is treated as posted earlier than its name says. Two small approximations in other directions. 79 training rows per day have a target containing a label from the held-out day through the anchor. Dropping them changes held-out MAE by 1.5% and the primary gain by 0.05 points. The prices of 12 runs reached the archive after the next run started, and 6 after the label file of their own hour, up to 56 minutes late.

bound5 uses unposted labels by design and must be labeled an oracle.

### 6.4 Other choices and counts (severity low unless noted)
- The raw method has exactly one more column than update (HB_BUSAVG change). Removing it changes raw by 0.004 score, adding it to update by 0.014. Raw beats update by 2.4% (locked, not significant). The claim that canceling system lambda helps is not supported by the test.
- Penalty grid. 5,993 of 20,876 pair-days pick the lowest penalty and 6,759 the highest. 61% of pair-days sit on an edge of the grid. 6,284 (30%) fall back to the last value for update, 12,620 (60%) for unbounded.
- DST. Nov 3 2024 hour-0 file is named 01:05 and read as standard time, so its labels arrive one hour late. 13 runs have a stale anchor (29 in all with 2025-02-06 below). Windows of Nov 4 to 10 drop 12 or 13 runs of the first hour, windows of Mar 10 to 16 2025 gain 11 or 12 runs from the day before, so seven days have eight folds, one with 11 or 12 rows. Nov 3 has 309 runs, Mar 9 285. Both days themselves are scored normally.
- Late file. The 15:00 file of Feb 6 2025 was posted at 18:20 (named retry). The prefix rule then gives 16 runs an older anchor than the one available. Conservative.
- Without Nov 3 to 10, Mar 9 to 16 and Feb 6 to 13 the primary gain is 39.0%.
- Runs with no shadow file. 586 runs in the year are called zero because prices are equal. One run is unknown (2025-05-10 20:20:08), because its prices differ by exactly one cent. Equal prices do not mean no binding constraint in 37 of 7,772 flat runs (0.48%), so about 3 of the 586 may be mislabeled.
- Unknown run. Scored out in the tests, but the summary tables (score_all, MAE, coverage, width) average over 107,158 runs and include it with a zero label. 1 run.
- NaN shadow prices. None. Max prices none. No negative price.
- Duplicate rows per (time, constraint, contingency). 0 of 1,261,122. drop_duplicates(keep first) has no effect and its sort is not stable. 183,077 rows share (time, constraint) with another contingency, which the element unit collapses by maximum.
- Constraint identity. 120 of 742 names carry more than one station or kV tuple and 128 of 1,968 pairs carry two. 34 pairs bind in both station orders, 4,206 of 434,191 binding rows are in the minority order, 319 of 20,876 pair-days have both in the window or the day. FORTMA_YELWJC1_1 | DBIGKEN5 alone flips direction 47 times and has 3,302 of those rows. The code keys on names and treats both as one label. Reversal changes the sign of the true shift factors. Not a validity error, but a limitation.
- MaxShadowPrice changes for 6 pairs. No label exceeds its cap in the test year. 914 rows equal their cap.
- Missing cells. 1,172 price cells at test runs, 1,120 at test anchors (nodes that drop out during the test day), 1,306 at fit anchors that lie before the window.
- Half-width is computed on clipped and floored estimates and compared with clipped test estimates. It is capped at cap. The cap on the width changes nothing in the year.
- Fit rows 2,004 to 2,124 per day. The 500-row rule never bites.
- run_dev.py (summarize) is imported by run_confirm.py but is not in the lock. Its last write is before the lock, so nothing changed, but the tables come from unlocked code. At the lock (13:40 local) the zips for Aug 22 2024 to Mar 31 2025 were already on disk. The lock proves the code was fixed, not that the data was unread.
- mass share 0.711. 29% of shadow-price mass sits outside the 60 pairs and is not scored.

## 7. Files
prep.py builds cache/ (473 MB from archive_raw, about 75 s). clean_v1.py and clean_v1_daily.csv are steps 1 and 2. clean_v2.py is the switchable version, match_24.log and match_year.csv are the match, waterfall_15.csv and drops.csv the attribution, compare.py the table script, audit_labels.py, audit_time.py, audit_pkl.py, diag.py (and *_year.log), leak_test.py and leak_control.py the audit, locked_bridge.py the read-only caller of the locked code.
