# Updating stale transmission shadow prices with fresh nodal prices

Code, protocols, lock files and per-run results for "Updating Stale Transmission Shadow Prices with Fresh Nodal Prices" by Jason Huang, Tyler Moua, Tanish Kolhe, Yash Shekhawat, Aniketh Nandipati and Ajay Agarwal, accepted as an oral at the AAAI-27 workshop on Physics-Governed AI for Energy (PGAI4E). Raw ERCOT reports are not included. Report data belongs to ERCOT and is subject to its terms, and `experiments/v4/fetch_archive.py` downloads it with your own ERCOT API account.

## What runs without the raw data

```
pip install -r requirements.txt
python check_release.py
python verify_scores.py
```

`check_release.py` regenerates the claim checks (`experiments/v5_paper/assert5.py` and `experiments/v6_paper/assert6.py`, which assert the strong sentences in the paper), the 1,200 number macros and the tables, and confirms each output is byte-identical to the shipped copy. `verify_scores.py` recomputes the primary gain for every period and monitored set from the per-run scores. Tested with Python 3.12.13.

## Layout

- `experiments/v4/` is the method (`core.py`), data code (`data.py`), statistics, run scripts and first protocol (`PROTOCOL.md`), with `LOCK.json` holding the SHA-256 hashes stored before year 1 was scored. Result files are `confirm_results.json` (year 1) and `ext_a`, `ext_b`, `ext_c_results.json` (periods A, B, C).
- `experiments/v5/` is the second protocol (`PROTOCOL2.md`, with its log of changes), the added comparisons (`extra.py`, `report2.py`) and `LOCK2.json` with its OpenTimestamps proof `LOCK2.json.ots`. `superseded_lock/` keeps the earlier lock and protocol that were replaced before any download, as the protocol log describes. All three proofs include their Bitcoin attestations, and `ots_verification.json` holds the check described under Lock timestamps.
- `experiments/v4_paper/` and `experiments/v5_paper/` hold the scripts and result files behind every number, table and figure. `derived5.json` and `r2_checks.json` need the raw download to rebuild.
- `experiments/v6_paper/` holds the scripts for the submitted version. `tables6.py` writes Tables 1 and 2, `assert6.py` checks the extra-trees, role, label-age, cap and late-file sentences, and `figures6.py` draws the figures. `paper_checks.py` needs the raw download and writes `paper_checks.json`, which holds the late price files per period, the gains with and without them, and the count of scored pair labels above the window cap. Figure 1b needs the raw download, because the shipped `example_day.json` leaves out the ERCOT shadow prices it plots.
- `pgai4e_team_v4/` holds the macros of the submitted paper, with the file and key behind each one in `numbers.ledger.csv`, and its generated tables. The macros added in the last revisions are in `numbers_extra.tex`, with their sources in `numbers_extra.ledger.csv`. `pgai4e_v5/` holds the same macros from an earlier draft and four more tables.
- `additional_experiments/` holds the scripts and outputs of the checks added after the locked runs, described under Later checks.
- `scores/` holds the score, absolute error, coverage and width of every run, method, period and monitored set, averaged over pairs, in time order.
- `pgai_v4/cleanroom/` is the second implementation written from the protocol text (`clean_v1.py`, `clean_v2.py`), the leakage test (`leak_test.py`, `leak_control.py`) and its report. Section 5 of `report.md` lists the choices the protocol text leaves open and what the locked code does for each. Run these scripts from their own folder.

## Rerunning from raw data

1. Put `ERCOT_API_USERNAME`, `ERCOT_API_PASSWORD` and `ERCOT_PUBLIC_API_SUBSCRIPTION_KEY` in `~/.ercot_env`. In `experiments/v4`, run `python fetch_archive.py --start 2024-08-22 --end 2025-09-02` for year 1 and `python fetch_archive.py --start 2025-08-22 --end 2026-11-02 --out archive_ext` for the later periods. Dates are posting times, end exclusive.
2. Run `python rerun.py` in `experiments/v4` for year 1. For the later periods add `--folder archive_ext --start 2025-09-02 --end 2025-12-04 --name ext_a`, and the same for B (`2025-12-05` to `2026-08-27`) and C (`2026-08-28` to `2026-10-31`).
3. Run `python rerun_extra.py` in `experiments/v5` with `--panel`, `--locked`, `--start`, `--end` and `--name`, as in `PROTOCOL2.md`.

Both run scripts refuse to start when a result file already exists or a locked file has changed. One line of `data.py` differs from the locked copy, the default folder for development data, which held a local path. `experiments/v4/LOCK_release.json` records both hashes. `rerun.py` and `rerun_extra.py` check every other locked file against `LOCK.json` and `LOCK2.json`, check `data.py` against `LOCK_release.json`, and then call the locked run scripts unchanged.

The 12 zone and hub prices and the extra-trees settings are in `experiments/v4/core.py`.

## Later checks

The scripts in `additional_experiments/` produce every number in `pgai4e_team_v4/numbers_extra.tex`. They need the raw download and the outputs of steps 1 to 3 above. Run them from their folder, for example `python strict_rerun.py`. They look for `experiments/` one level up, or under `PROJECT_ROOT` if it is set.

- `timing_sets.py` writes `timing_sets.json`. For each period it counts two kinds of scored runs. Late delivery covers runs whose own prices were posted after the next run had started. An unavailable anchor covers runs whose anchor prices were posted after their own. The script shows that no run is in both groups and checks each label file's time against the archive's posting time. It also checks that no anchor, daily fit, monitored set or cap uses a file posted after the run's prices.
- `strict_rerun.py` writes `strict_rerun.json` and `late_runs.csv`. It gives each run with an unavailable anchor the newest anchor whose label and prices were public and drops the late runs. The daily fits stay the same, and it recomputes each period's gain. Called with the original anchors, it reproduces the locked per-run scores exactly. `late_runs.csv` lists the 72 affected runs with their posting times.
- `strict_availability.py` and `timing_audit.py` are earlier forms of these checks. `verify_headline.py` recomputes the headline numbers from the locked per-run results.
- `missing_labels.py` compares the locked runs with a rerun that also scores runs without a label file. `rerun_unknown.py` makes both reruns (`orig_y1`, `unknown_y1`, `orig_b`, `unknown_b`) and `silent_runs.py` finds the equal-price runs. The reruns are pickles and are not shipped.
- `label_sensitivity.py`, `age_persistence.py`, `blocks.py`, `tallies.py` and `units_check.py` back the remaining macros, as the ledger shows. `identity.py` compares a rerun with the locked results.

Price posting times are matched to runs in UTC, which matters on the two days the clocks fall back.

## Lock timestamps

`python tools/verify_ots.py` needs network access and the `opentimestamps` package. It checks each proof in `experiments/v5` in four steps.

1. The proof commits to the SHA-256 of its lock file.
2. The script recomputes the commitment at each Bitcoin attestation.
3. It fetches that block's header from two public explorers and checks the header's hash and proof of work.
4. It compares the commitment with the header's merkle root.

The results are written to `experiments/v5/ots_verification.json`. `ots verify` with a local Bitcoin node checks the same thing.

| Lock file | Locked at (UTC) | First block | Block time (UTC) |
|---|---|---|---|
| `superseded_lock/LOCK2.json` | 2026-11-25 19:12:29 | 977558 | 2026-11-25 19:17:11 |
| `superseded_lock/LOCK2_b.json` | 2026-11-25 19:12:44 | 977558 | 2026-11-25 19:17:11 |
| `LOCK2.json` | 2026-11-25 20:17:42 | 977567 | 2026-11-25 20:39:39 |

The first panel for periods A to C, where their prices and shadow prices were first read, was written at 20:50:39 UTC by local file time. Local file times are not attested. Block times are set by miners and only loosely constrained.

