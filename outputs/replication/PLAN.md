# Does the backwards ranking repeat?

Written on 26 December 2026, before any of these runs. All results get published, whatever they show.

"Backwards" means an AUC below 0.5 on the new items. All fits use Thinking at `micro` effort with log loss.

**Second dataset:** UCI 357, Occupancy Detection. Room sensors, recorded in three separate periods; the target is whether the room is occupied. Each period is the new group once. The model gets the other two periods (thinned evenly to at most 1,500 rows each) plus the first labels of the new period, up to 50 but only until the first change, so they all belong to one class (50, 16 and 36 labels). It judges the rest, thinned evenly to at most 3,000 rows. No model gets the date.

- It **repeats** if at least 2 of 3 runs are backwards with `group_col` = period and not backwards without it.
- It **partly repeats** with 1 of 3.
- It **does not repeat** with 0 of 3.

**Other random seeds:** the six rig runs again with seeds 1 and 2, with and without `group_col`. The first result used seed 0 and was backwards in 4 of 6 runs with `group_col` and in 0 of 6 without. It holds if at least 6 of the 12 new runs are backwards with `group_col` and at most 1 of 12 without.

**Fix and check:** both datasets also get many small groups (ten rows in a row; rig with seed 1 only). Every Thinking run is compared with a Standard run; a negative ranking agreement is an alarm.

## Added on 27 December 2026: slightly different training rows

Written after the seed runs on the rig and the room-occupancy runs, and before any run described here. The seed runs turned out to be no fresh evidence: with `group_col`, seeds 1 and 2 return the same predictions as seed 0. So we change the training rows instead.

For each of the six rig cases, two random draws keep 80% of the old rows, chosen in blocks of ten consecutive cycles within each of the two old cooler conditions. The 50 first labels of the new condition and all rows to judge stay the same. Seed 0, `micro`, log loss, each draw with and without `group_col`: 24 fits.

- It **holds** if at least 6 of 12 runs are backwards with `group_col` and at most 1 of 12 without.
- We also report how many of the 12 runs give the same outcome (backwards or not) as the same case with all rows.

The check compares each run with the Standard run on all rows, to save tokens. The draws overlap and come from one machine, so this tests how fragile the flip is, not how common it is elsewhere. Runs with `group_col` go first; if the token limit stops the rest, we say which are missing.

## Results (27 December 2026)

- **Second dataset: partly repeats.** 1 of 3 backwards with `group_col` (AUC 0.006), 0 of 3 without, 0 of 3 with small groups.
- **Other seeds: rule met, but no new evidence.** 8 of 12 backwards with `group_col`, 0 of 12 without, 0 of 6 with small groups. With `group_col`, the predictions are the same for every seed.
- **Different training rows: holds, exactly at the limit.** 6 of 12 backwards with `group_col`, 0 of 12 without. 10 of 12 end like the same case with all rows. All 24 runs finished.
