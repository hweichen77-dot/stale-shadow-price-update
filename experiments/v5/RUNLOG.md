# Run log
- 11:54 to 12:10 PST: five download attempts stopped with HTTP 400, see PROTOCOL2.md log.

## Nov 25 2026, extension periods run once under LOCK2 (third lock)
- Download finished 12:49 PST: 32 zips, no partial files, one price document (1227584396, May 16 2026 18:35:19) could not be served and is recorded in archive_ext/failed_lmp_2026-05-01_2026-06-01.json.
- ext_b done 15:16, ext_a done 16:27, ext_c done 17:16. Worst gap to locked run 1 under 3e-15 in all three.
- B primary, update vs last on 60 pairs: +33.5% [25.9, 40.8], p < 0.001. Passed.
- B secondary family: noprice, inverse_fair, limits_neither favor update after Holm. shiftmap not detectably different. raw beats update by 2.9% [0.4, 5.2], Holm p 0.04, sign against the hypothesis.
- A and C descriptive: primary-style gain +35.8 [29.0, 42.0] and +38.3 [29.9, 46.3].
