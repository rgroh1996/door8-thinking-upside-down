# Details

The full numbers behind the [README](README.md): every setup, the belt simulation, the data and the limits.

## Elf Marzipan's Rule of Thumb

| Situation on the Workshop Floor | Switch Thinking… | Why (Measured on Live `TabPFN-4`) |
|---|---|---|
| **1. Regime shift on wide raw sensors, skewed startup labels** *(170 waveform features, 50 labels from a new setting)* | **ON (without few-group `group_col`) + Holding Chute** | Plain `Thinking` cuts log loss **`-27.6%`** (`0.692 → 0.500`, `3/3` runs) where rolling features fail (`0.770`), and **`Standard + Holding Chute`** cost `8–10%` less than `Standard only` on the belt, though that could still be noise (95% interval −10 to 139 per 1,000 items, around a saving of 57). |
| **2. Time-ordered planning without hand-built lags** *(`time_col` available, no feature engineering yet)* | **ON (`time_col`) — until you write 3–5 rolling features** | `Thinking + time_col` beats plain `Standard` in **`3/3` months** (`-12.1%` log loss, `0.219 → 0.192`), whereas `Thinking` *without* `time_col` gains nothing (`0.222`). Once 5 rolling lags are added, `Standard` (`0.197`, `12k` tokens, `2.2 s`) nearly matches `Thinking` (`214k` tokens, `4.5 min`). |
| **3. `group_col` has only a handful of groups (`K = 3`) or a 1-class startup group** | **LEAVE `group_col` OFF** *(or split into many small groups)* | Passing `group_col` with 3 settings turned `Thinking` **upside down** (`AUC 0.000–0.191`) in **`4 of 6`** rig runs and `1 of 3` room-occupancy runs with no warning. Omitting `group_col` or grouping into ~154 ten-cycle blocks restored `AUC 0.869–1.000` (`6/6`). |
| **4. Before trusting any `Thinking` fit in production** | **Run the `12k`-token Zero-Label Rank Check** | Spearman rank agreement (`beat_the_clock.check.agreement`) against one cheap `Standard` prediction on unlabeled items caught **`12 of 12`** inverted runs with **`0 of 57`** false alarms, one of them only just (`r = −0.06`). |
| **5. Easy/saturated checks or tiny offline gains with 5-minute fits** | **OFF** | On `rig_valve`, `Standard` already hits `AUC 1.000` in `1.4 s`. On `100k`-row `Citi Bike`, `Thinking + groups + rolling` edges out `Standard + rolling` offline (`+3.0%` log loss, `0.252 → 0.244`), **but the holding chute costs `1–6%` more than `Standard + rolling` on a moving belt**. Even with free waiting it shows no saving (−15 per 1,000 items, −34 to 3). |

---

## 1. When `group_col` Turns Thinking Upside Down — and How to Catch It Without Labels

When the hydraulic rig switches to a cooler condition it has never run, the first 50 cycles are labelled and the model judges the remaining ~680 cycles. Passing the cooler condition (`3%`, `20%`, `100%`) as `group_col` looks natural—and silently flips `TabPFN-4 Thinking`'s ranking backwards in **4 of 6** runs:

![Thinking with and without group_col on all six rig runs](outputs/figures/2_six_runs.png)

| Rig Run *(new setting held out after 50 startup cycles)* | `Standard` | `Thinking` (`group_col` = 3 settings) | `Thinking` (no `group_col`) | `Thinking` (`group_col` = ~154 ten-cycle blocks) |
|---|---:|---:|---:|---:|
| **Accumulator**, cooler at `3%` | `0.927` | **`0.156`** *(backwards)* | `0.863` | `0.869` |
| **Accumulator**, cooler at `20%` | `0.997` | **`0.191`** *(backwards)* | `1.000` | `1.000` |
| **Accumulator**, cooler at `100%` | `0.985` | `0.999` | `0.988` | `1.000` |
| **Valve**, cooler at `3%` | `1.000` | **`0.140`** *(backwards)* | `1.000` | `1.000` |
| **Valve**, cooler at `20%` | `1.000` | `1.000` | `1.000` | `1.000` |
| **Valve**, cooler at `100%` | `1.000` | **`0.000`** *(backwards)* | `1.000` | `1.000` |

*(Metric: ROC-AUC on the remaining stream of the new setting; `0.5` = coin flip, `< 0.5` = backwards.)*

**Why it happens (`scripts/diagnose_groups.py`):** There are only 3 cooler groups, and the 50 startup cycles of the new group all belong to one class (`all 0` or `all 1`). Because Thinking keeps whole groups together during internal validation/calibration, 3 groups with a single-class group leave degenerate out-of-fold splits:
- **Many small groups (~154 ten-cycle blocks):** all **6 of 6** runs work (`AUC 0.869–1.000`), with no extra labels.
- **50 startup labels covering both classes:** all **6 of 6** runs reach `AUC 1.000` (spread across the run, so they also carry more signal).
- **Only the 2 old settings in train (`K = 2` groups):** 5 of 6 are no longer backwards, while `accumulator @ 20%` still inverts (`AUC 0.007`).

![Many small groups or no groups fix all six runs](outputs/figures/4_fix.png)

**Zero-label guardrail (`src/beat_the_clock/check.py`):** Compare Thinking's ranking on the unlabeled test items against one cheap `Standard TabPFN-4` pass:

| Pre-Deployment Check | Backwards Runs Caught | False Alarms | Extra Cost |
|---|---:|---:|---|
| **Negative Spearman rank agreement (`r < 0`) with `Standard TabPFN-4`** | **`12 of 12`** | **`0 of 57`** | `12k–28k` tokens, **0 labels** |
| In-sample `AUC < 0.5` on Thinking's own training rows (`alarm.json`, pilot runs only) | `4 of 5` | `0 of 31` | 1 extra predict call |

![A cheap Standard run catches all twelve backwards runs](outputs/figures/3_catch.png)

*(Caveat: one degraded run scored `AUC 0.516` with `r = +0.24` while healthy runs sat at `r ≥ +0.54`, and the check requires `Standard` itself to rank reasonably.)*

### Does it repeat?

We wrote the rule down before running anything: [`outputs/replication/PLAN.md`](outputs/replication/PLAN.md).

**Second dataset: partly.** Room sensors, three recording periods; is the room occupied? Each period is the new group once, and its first labels (50, 16 and 36) are all "occupied".

| New period | `Standard` | `Thinking` (`group_col` = 3 periods) | `Thinking` (no `group_col`) | `Thinking` (small groups of ten rows) |
|---|---:|---:|---:|---:|
| **1** | `0.991` | `0.993` | `0.990` | `0.992` |
| **2** | `0.994` | `0.995` | `0.996` | `0.994` |
| **3** | `0.997` | **`0.006`** *(backwards)* | `0.996` | `0.997` |

The rule asked for 2 of 3 to call it repeated; 1 of 3 counts as "partly". The check caught the backwards run (agreement `−0.91`), and both fixes worked in all three periods.

**Other random seeds: no new evidence.** Seeds 1 and 2 on the six rig cases gave `8 of 12` backwards with `group_col`, `0 of 12` without, and `0 of 6` with small groups (seed 1). That meets the rule we wrote, but the rule assumed that a new seed gives a new result. It doesn't: with `group_col`, seeds 1 and 2 returned the same predictions as seed 0 to the last stored digit, so the same four cases came out backwards again. The flip is stable, not more common.

**Slightly different training rows: it holds, just.** Because the seeds told us nothing, we trained each rig case twice more on a random 80% of the old rows (blocks of ten cycles; first labels and rows to judge unchanged). The rule, again written first, asked for at least 6 of 12 backwards with `group_col` and at most 1 of 12 without. We got exactly **`6 of 12`** and **`0 of 12`**.

| Rig case | All rows, `group_col` | Draw 1, `group_col` | Draw 2, `group_col` | Draws 1 and 2, no `group_col` |
|---|---:|---:|---:|---:|
| **Accumulator**, `3%` | **`0.156`** | **`0.137`** | `0.778` | `0.842`, `0.862` |
| **Accumulator**, `20%` | **`0.191`** | **`0.295`** | **`0.065`** | `1.000`, `1.000` |
| **Accumulator**, `100%` | `0.999` | `0.999` | `0.988` | `0.994`, `0.990` |
| **Valve**, `3%` | **`0.140`** | **`0.314`** | **`0.178`** | `1.000`, `1.000` |
| **Valve**, `20%` | `1.000` | `1.000` | `1.000` | `1.000`, `1.000` |
| **Valve**, `100%` *(the README figure)* | **`0.000`** | **`0.000`** | `1.000` | `1.000`, `1.000` |

*(AUC; bold = backwards.)* 10 of the 12 runs ended like the same case with all rows. The other two came out right, among them the case in the README figure. So the flip is fragile: a small change in the rows can switch it on or off. The draws share most of their rows and come from one machine, so they don't say how common it is elsewhere.

**The default Thinking level: the same result.** All runs above use `micro`, the smallest level. `medium` is what you get when you switch Thinking on without choosing a level. We ran the six rig cases with `group_col` once more at `medium`; the rule, written first, asked for at least 3 of 6 backwards. We got **`4 of 6`**, and all six runs returned the same predictions as `micro` to the last stored digit. The check caught all four, with no false alarm on the other two.

Our best guess at the reason: a higher level mainly allows a longer search, and with `group_col` the search ended after `15–34 s` at both levels. Without `group_col`, `micro` stopped at about `60 s` in all six cases, which looks like a time limit, so a higher level might change something there. We did not test that. The six runs cost `195,806` tokens in total, about as much as at `micro`, although the quoted maximum is 12 times higher. *(`scripts/medium.py`, `outputs/replication/summary_medium.json`)*

**The check over all different runs:** it caught `12 of 12` backwards runs with `0 of 57` false alarms (36 pilot runs, 9 on room occupancy, 24 with changed rows; seed repeats and the identical `medium` runs not counted). One catch was close: accumulator at `20%`, draw 1, had an agreement of only `−0.06`. All good runs were at `+0.54` or higher, so treat an agreement near zero as a warning too.

With all training rows, the flip appeared in 5 of 9 different cases with a few big groups. We can't yet say in advance which cases flip.

---

## 2. Accuracy vs. Compute Trade-Off Across All 6 Arms

Before the first `TabPFN-4` result, we fixed a strict gate (`src/beat_the_clock/analysis.py`): **`Thinking + context` (`think_context`) had to beat the best `Standard` arm—including `Standard + hand-made rolling features`—with a 95% block-bootstrap log-loss interval above zero.**

By that rule, **`Thinking + context` alone scored `NO-GO` on all three tasks** (sunk by the 3-group inversion on the rig, tied by cheap rolling lags on steel, and missing rolling arrival features on Citi Bike). Evaluating the **complete 6-arm matrix** (`pareto.png`) shows where another setup did better. We looked at these afterwards, so they are leads, not proof:

![Accuracy vs API token Pareto frontier across all 6 arms](outputs/figures/pareto.png)

![Thinking compared with the best Standard version on three datasets](outputs/figures/5_score.png)

### Complete Live `TabPFN-4` Benchmark (`mean` over 3 replicates per task)

| Task *(3 replicates each)* | Model Arm | Log Loss ↓ | ROC-AUC ↑ | PR-AUC ↑ | Fit Wall `s` | Predict `s` | Tokens / Run |
|---|---|---:|---:|---:|---:|---:|---:|
| **Hydraulic rig: weak accumulator** *(1,523 train → ~685 stream × 170 cols)* | `Standard` *(best Standard)* | `0.6915` | **`0.9696`** | **`0.9617`** | `2.0 s` | `8.6 s` | `12,000` |
| | `Standard + groups` | `0.7119` | `0.9619` | `0.9530` | `1.6 s` | `0.8 s` | `12,000` |
| | `Standard + rolling` *(34 cols)* | `0.7704` | `0.9662` | `0.9573` | `2.1 s` | `0.9 s` | `12,000` |
| | **`Thinking (no context)`** | **`0.5004`** | `0.9503` | `0.9331` | `68.5 s` | `6.2 s` | `60,697` |
| | `Thinking + context` *(3 groups)* | `0.8438` | `0.4487` | `0.5814` | `25.0 s` | `9.2 s` | `28,893` |
| | `Thinking + context + rolling` | `0.8377` | `0.5376` | `0.6508` | `28.8 s` | `9.4 s` | `30,446` |
| **Steel plant: power peaks** *(~19k–31k train → 2,880 stream × 5–10 cols)* | `Standard` | `0.2188` | `0.8570` | `0.2270` | `1.8 s` | `1.3 s` | `12,000` |
| | `Standard + rolling` *(best Standard)* | `0.1973` | `0.8586` | `0.2406` | `2.2 s` | `1.4 s` | `12,000` |
| | `Thinking (no context)` | `0.2215` | `0.8572` | `0.2270` | `268.7 s` | `14.2 s` | `215,775` |
| | **`Thinking + context (time_col)`** | **`0.1923`** | **`0.8725`** | **`0.2636`** | `269.2 s` | `16.4 s` | `214,128` |
| | `Thinking + context + rolling` | `0.1933` | `0.8649` | `0.2614` | `269.4 s` | `17.1 s` | `223,020` |
| **Citi Bike: empty-dock crisis** *(100,000 train → 4,000 stream × 11–16 cols)* | `Standard` | `0.2779` | `0.6433` | `0.2385` | `2.3 s` | `4.3 s` | `27,927` |
| | `Standard + groups` *(~2,290 docks)* | `0.2800` | `0.6448` | `0.2371` | `2.2 s` | `6.3 s` | `28,062` |
| | `Standard + rolling` *(best Standard)* | `0.2517` | **`0.7099`** | **`0.2578`** | `2.4 s` | `7.3 s` | `28,601` |
| | `Thinking (no context)` | `0.2815` | `0.6351` | `0.2307` | `306.6 s` | `18.3 s` | `299,780` |
| | `Thinking + context` *(`group_time_col`)* | `0.2877` | `0.6189` | `0.1268` | `329.7 s` | `18.6 s` | `303,979` |
| | **`Thinking + context + rolling`** | **`0.2441`** | `0.7010` | `0.2213` | `329.8 s` | `18.7 s` | `305,319` |
| **Hydraulic rig: slow valve** *(saturated control, 170 cols)* | `Standard + groups` *(best Standard)* | `0.0119` | **`1.0000`** | **`1.0000`** | `1.3 s` | `0.8 s` | `12,000` |
| | **`Thinking (no context)`** | **`0.0089`** | **`1.0000`** | **`1.0000`** | `68.5 s` | `5.8 s` | `60,849` |
| | `Thinking + context` *(3 groups)* | `0.9114` | `0.3801` | `0.5591` | `25.0 s` | `4.4 s` | `29,344` |

*(One slow 24 s call lifts the rig's average `Standard` predict time to 8.6 s; the other two took 0.8 s.)*

*(Additional single-run probes in `outputs/diagnostics/candidate_probe.json`: on 1,776-column `Bioresponse` and 72-sensor `Ozone-8hr`, `Standard` in `2–3 s` tied `micro` Thinking at `0.4087` vs `0.4098` and `0.1008` vs `0.1005` log loss. One run each, so this only shows no gain here. Two token counts are empty, because the meter also counted other runs at that time.)*

---

## 3. Beat the Clock: Moving Conveyor & Holding Chute App

Offline metrics still don't answer Marzipan's operational question: **what happens to the belt during the `68–330 s` while Thinking fits?** Both `src/beat_the_clock/clock.py` and the standalone browser app [`app/index.html`](app/index.html) simulate four live policies (tested for exact item-by-item parity in `tests/test_app.py`):

![Animated 3-lane conveyor replay on recorded live TabPFN-4 predictions](outputs/figures/belt_teaser.gif)

| Policy | What Happens While `TabPFN-4 Thinking` Fits | Rig Cost / 1k (`1 item / 2 s`, `3-group bug` → `no group_col`) |
|---|---|---:|
| **Wait, ship blind** | Nobody inspects until Thinking finishes fitting (`23–68 s` of uninspected items) | `1,755` → `907` |
| **Standard only** | Instant `Standard TabPFN-4` (`~2 s` fit) decides every item immediately | `650` |
| **Standard + Holding Chute** | `Standard` clears obvious items; close calls (`20%` nearest cost threshold) wait up to `max_hold_s` for `Thinking` | `1,209` *(inverted)* → **`593`** |
| **Hold everything** | Every item waits in the chute up to `max_hold_s` | `1,666` → `587` |

*(Costs are measured in units of needlessly scrapped good items, with default `cost_escape = 10`, `cost_scrap = 1`, `cost_hold = 0.02`. On `rig_accumulator`, the `+57.5` saving per 1,000 items of `Standard + Holding Chute` over `Standard only` has a 95% interval from `−10.1` to `+138.6`, so it could be noise.)*

![Operational Holding Chute savings across belt speed and maximum holding time](outputs/figures/clock_map.png)

The phase map (`clock_map.png`) shows three patterns:
1. **Broken vs. Fixed Rig (Panels 1 & 2):** With `3-group group_col`, holding close calls for Thinking loses up to **`-87%`** once items wait long enough (`≥ 26 s`) for the inverted predictions to arrive. Dropping `group_col` turns the grid **blue (`+8% to +10%`)**, but the 95% interval excludes zero in only 2 of 72 cells.
2. **Engineered Lags Neutralize Waiting (Panel 3):** On `steel_peak`, `Thinking + time_col` saves up to `+7.1%` over plain `Standard`, **but `0%` (`-1.5% to +1.7%`) over `Standard + rolling`**.
3. **Offline Winner, Online Loser (Panel 4):** On `Citi Bike`, `Thinking + context + rolling` wins offline log loss (`+3.0%`, `95% CI [+0.9%, +5.1%]`), **yet turns red (`-1% to -6%`) on the belt** and free waiting would not turn it into a saving.

---

## 4. Datasets & Leakage Guardrails

| Task | Clock Start (`t = 0`) | Stream Size | Context Columns Tested |
|---|---|---|---|
| **Hydraulic rig: weak accumulator** ([UCI 447](https://archive.ics.uci.edu/dataset/447)) | Switched to unseen cooler condition, first `50` cycles labelled | `3` settings × `~685` cycles (`170` waveform cols) | `group_col="setting"` |
| **Hydraulic rig: slow valve** *(control)* | Same | `3` settings × `~685` cycles | `group_col="setting"` |
| **Steel plant: power peaks** ([UCI 851](https://archive.ics.uci.edu/dataset/851)) | Next day planned (`≥ 24 h` causal lag) | `3` months × `2,880` 15-min slots | `time_col="slot"` |
| **Room occupancy** *(replication only)* ([UCI 357](https://archive.ics.uci.edu/dataset/357)) | New recording period, first labels up to the first change (`50`, `16`, `36`) | `3` periods, up to `3,000` rows each (no date column) | `group_col="setting"` |
| **Citi Bike: empty-dock crisis** *(NYC rides)* | `06:00` start, labels known only up to `05:00` (`60 min` embargo) | `3` days × `4,000` check-outs (`100k` train) | `group_col="station_code"`, `group_time_col="minute"` |

**Leakage trap removed & tested (`tests/test_tasks_and_models.py`):** In UCI 447, the lab repeated the exact same fault schedule in every cooler condition—any model given the cycle index reaches `AUC 1.000` by memorizing schedule position. Cycle index is stripped from every arm, and an automated LightGBM leakage test asserts that context columns alone stay below `0.75` AUC on every dataset.

---

## 5. Quickstart & Zero-Token Reproduction

All recorded live `TabPFN-4` predictions, timings, and diagnostics are committed in [`outputs/cache/`](outputs/cache/) and [`outputs/diagnostics/`](outputs/diagnostics/). Regenerating every chart, the animated GIF, `app/data.js`, and running the full test suite uses **zero API tokens**:

```bash
uv sync --python 3.12 --extra dev
uv run pytest -q
uv run python scripts/story.py                      # figures 1 to 5
uv run python scripts/report.py --backend tabpfn4   # pareto.png, clock_map.png, belt_teaser.gif & app/data.js
open app/index.html                                 # interactive conveyor belt & Holding Chute simulator
```

To run fresh live `TabPFN-4` calls (requires `TABPFN_TOKEN` in `~/.env` or `./.env`):

```bash
uv run python scripts/quota.py --quotes             # check quota & max quote (0 tokens)
uv run python scripts/run.py --backend tabpfn4 --budget 3000000
uv run python scripts/run.py --backend tabpfn4 --budget 900000 --stage controls
uv run python scripts/run.py --backend tabpfn4 --budget 4700000 --stage full
uv run python scripts/diagnose_groups.py trigger
uv run python scripts/diagnose_groups.py alarm
uv run python scripts/replicate.py --budget 3000000 # second dataset and other seeds; waits by itself at the limit of 30 Thinking fits per hour
uv run python scripts/replicate.py --rows --budget 1200000 # the rig with 80% of the old rows
uv run python scripts/replicate.py --summary        # 0 tokens; add --rows for the second part
uv run python scripts/medium.py --budget 4500000      # the rig with group_col at the default level; without --budget it only prints the table
```

`run.py` quotes the maximum token cap via `estimate_cost()` before every API call, halts cleanly if a call could exceed `--budget`, and resumes completed or pending server fits from cache without paying twice. The UCI datasets download automatically; Citi Bike reads the Door 1 parquet pool (`DOOR1_PARQUET`). Without it, the repo's `outputs/bikes_answers.csv` is enough to redraw the figures, but not to run the bike fits again.

---

## 6. Limitations

- **Scope of the `group_col` inversion:** Observed on two datasets (4 of 6 rig cases, 1 of 3 room-occupancy cases), at `thinking_effort="micro"`. `medium` was tried only on the six rig cases with `group_col` and gave identical predictions; higher levels, and `medium` without `group_col`, are untested. Other seeds give the same result, so they add no evidence. On Citi Bike (`~2,290` station groups), `group_col` did not invert rankings.
- **Batch group scoring:** `predict_proba()` scores a test stream batch at once; when `group_col` is active, server-side group summaries may pool across test rows sent in the same batch (including the 154 ten-cycle groups).
- **Simulated belt parameters & parallel billing:** Labels, probabilities, and server fit/predict durations come from live `TabPFN-4` runs, while belt speed, hold limits, and scrap/escape costs are user-configurable parameters in `app/index.html`. Parallel fits (`--parallel 6`) compute per-run fit tokens from server `elapsed_s × 800 tok/s` + `estimate_cost(operation="thinking_predict")` (within 1% of the bill for the pilot's Thinking fits; later bills include other calls made at the same time, so they can't be compared).
- **Sample size across regimes:** Block-bootstrap intervals capture within-stream item dependence; `3` settings, months, or days per task remain a small sample of operating regimes.
