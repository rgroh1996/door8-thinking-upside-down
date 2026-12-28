# One extra argument turned TabPFN-4 Thinking upside down

**Advent of TabPFN-4, Door 8**

## The task

A real hydraulic machine pumps oil in a circle. TabPFN-4 has to find the cycles where the valve is faulty.

![Top: a simplified drawing of the machine, with a pump, a valve, an oil tank and a cooler. Bottom: each one-minute cycle becomes one table row with 170 sensor numbers, the cooler condition and the answer, which is missing for the last 691 cycles](outputs/figures/0_machine.svg)

Each one-minute cycle is one row. TabPFN-4 sees 1,514 rows with the answer and fills in 691 new ones, from a cooler condition it has barely seen.

## The surprise

`group_col` tells TabPFN-4 which rows belong together, like several visits of the same patient. We gave it the blue column, the cooler's condition (called `setting` in our data). It should help: Thinking then has to test itself on a condition it did not learn from, much like the real task. Instead, this happened:

![Standard and Thinking put the faulty cycles on the right. Thinking with group_col puts them on the left.](outputs/figures/1_flip.png)

Each thin line is one cycle, sorted by the model from "fine" to "faulty". Red belongs on the right. With `group_col`, **Thinking calls the faulty cycles fine and the fine ones faulty, and shows no error.**

It wasn't a one-off:

| Backwards runs | With `group_col` | Without |
|---|---|---|
| Machine: two parts, three cooler conditions | **4 of 6** | 0 of 6 |
| Machine again, with 80% of the old rows | **6 of 12** | 0 of 12 |
| Second dataset: is a room occupied? | **1 of 3** | 0 of 3 |

**A higher Thinking level didn't help.** These runs use `micro`, the smallest level. We repeated the first six runs with `group_col` at `medium`, the default level, and got exactly the same predictions.

[Prior Labs' own guide](https://docs.priorlabs.ai/cookbook/experiment_with_thinking_mode) uses `group_col` with three big groups too, and there it helps. One difference: we also had a few answers from the new group, all the same.

**Probably why:** there are only three groups, and the few known answers from the new one are all the same. That isn't enough for Thinking to test itself fairly.

## What you can do

- **Check it:** run Standard too and compare the two orders. If they are opposite or have little in common, don't use Thinking's result. This needs no labels. It caught all 12 backwards results in 69 Thinking runs, one of them only just, with no false alarms.
- **Fix it:** leave `group_col` out, or use many small groups instead of a few big ones. Or keep `group_col` and turn Thinking off: that never flipped on the machine (0 of 6).

## So, Thinking on or off?

The best Standard version against the best Thinking version. The error is log loss, so lower is better:

| Task | Error: Standard → Thinking | Training time | Tokens | Worth it? |
|---|---|---|---|---|
| Machine: is the pressure store weak? | 0.69 → **0.50** | 2 s → 69 s | 12k → 61k | **Yes**, without `group_col` |
| Steel plant: will power use peak? | 0.197 → 0.192 | 2 s → 4.5 min | 12k → 214k | **No**, could be chance |
| Citi Bike: will the station run empty? | 0.252 → 0.244 | 2 s → 5.5 min | 29k → 305k | **Rarely**, small gain |

[DETAILS.md](DETAILS.md) has the plot of accuracy against tokens for all versions (Pareto), and a map of when waiting for Thinking pays off on a moving belt.

**Turn Thinking on when** the new data differs from what the model has learned, a wrong answer is expensive, and you can wait a minute or more. Then check its order.

**Leave it off when** Standard is already almost perfect or you need the answer in seconds. If your data is ordered in time, first try a few columns that sum up recent values.

## Try it

Open `app/index.html` and flip the switch. To redraw the pictures and run the tests from our saved results, without any tokens:

```bash
uv sync --python 3.12 --extra dev
uv run python scripts/story.py
uv run pytest -q
```

**Limits:** we tried `medium` only on the machine with `group_col`, and no higher level. We can't say in advance when the flip happens: a small change in the rows can switch it on or off, even for the case in the picture. We picked the best versions in the second table after seeing the results. On the machine, Thinking gave better probabilities, but a slightly worse order than Standard. All numbers, sources and commands are in [DETAILS.md](DETAILS.md).
