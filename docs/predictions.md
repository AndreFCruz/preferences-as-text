# Evaluate your own predictions

Any model can be evaluated: give every candidate of a split a score, higher for items the user is more likely to
choose.

## In Python

`my_model` stands for your model. It gets the pairs without their labels and returns one score per pair.

```python
import textprefbench

bench = textprefbench.load()
candidates = bench.candidates("amazon_movies_tv", "test")          # user_id, item_id, label
pairs = candidates[["user_id", "item_id"]]
predictions = pairs.assign(score=my_model(pairs))
per_user, means = textprefbench.evaluate(candidates, predictions)
```

The [Python API](python-api.md#data) lists the tables a model can read: profiles, tags, histories, item descriptions
and pooled interactions. Fit and tune on the `train` split, and keep the test labels out of training and ranking.

## From files

Predictions are Parquet or CSV files with the columns `user_id`, `item_id` and `score`.

```bash
textprefbench evaluate predictions.parquet --dataset amazon_movies_tv
textprefbench evaluate predictions/                      # a folder of <dataset>.parquet, .csv or .csv.gz
textprefbench evaluate predictions/ --save metrics.json  # also write the means with 95% intervals
```

| Predictions for | Option |
|---|---|
| every user of the test split | none |
| the train split | `--split train` |
| the first N users of the benchmark's [sample](data.md#sampling-order) | `--max-users N` |
| some other users | `--partial`: evaluates the users whose candidates all have a score, and prints how many they are |

A file that misses users is refused without one of the last two options. Metrics are averaged over users, and tied
scores count as their expected value over all orders ([metrics](metrics.md)).

## Compare

`textprefbench baselines` prints the reference methods on every user of the split ([score the baselines](baselines.md));
the [leaderboard](https://andrefcruz.github.io/preferences-as-text/benchmark.html) shows them with the language
models. Compare means over the same users only:

- if you evaluated the first 100 test users (`--max-users 100`), add `--matched`, which scores the baselines on them; the
  GPT-6 rows cover only these users;
- for other users, write the baselines' scores of the same split with `--export DIR`, keep the rows of your users and
  evaluate that file with the options you used for yours.
