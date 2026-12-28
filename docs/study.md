# Tags and tuning

How `textprefbench tags` turns profiles into item tags, and how `textprefbench tune` fits and selects the reference methods.
The commands of a whole study, from the data to the figures, are in
[Run the pipeline with any model](paper/index.md#run-the-pipeline-with-any-model).

## Profiles of both splits

Each split's tag vocabulary comes from its users' tags, and the MLP of the test split reads the profiles of both:

| Step | Needs your own profiles of |
|---|---|
| `tags --split train`, `tune grid`, `tune fit` | every train user (train tuning can start before the test profiles exist) |
| `tags`, `tune select` | every user of both splits |
| `run --profiles` | the users it samples, in its split |

`tags` and `tune` refuse a profile set that misses users and name the fix. A user whose reply never yields a tag list
(cut at the token limit, a refusal, no bracketed list) usually needs more `--attempts` or a larger `--set
sampling.max_tokens`; both are settings of the profile run, so profile again into a new `--out`. If some users still
fail, `--allow-missing-profiles` lets `tags` and `tune` go on: those users add no tags to the vocabulary and get an
empty tag list (tag overlap 0, all-zero MLP user features). Their number is recorded in the item tags' provenance and
the result files.

## Item tags

`textprefbench tags` makes the categorical representation from the profiles of `--profiles` (the published ones
without it):

- user tags: the profiles' `tags` (the last bracketed list of each answer, as `profile` parses it);
- vocabulary of a split: the sorted distinct tags of that split's profiles;
- item tags: for every catalogue item, the K = 5 tags of the vocabulary most similar by cosine, most similar first,
  with Qwen/Qwen3-Embedding-8B at the revision of the benchmark's item tags (`--embedder`, `--embedder-revision`);
- item text: Goodreads: the item text with up to five community reviews (`text_full`). Amazon: the concise text
  (`item_metadata.text_concise`) with the first three of those reviews. Both are the clean release rendering.

Items are embedded as queries with the source's instruction prompt (`textprefbench.text.prompts.TAG_QUERY`), in
blocks of `--batch-size` (50) items in item id order. Output, per dataset and split:

```
<out>/<dataset>/item_tags-<split>.parquet    item_id, vocabulary, tags: the benchmark's item_tags columns
<out>/<dataset>/item_tags-<split>.json       profiles digest and writer, embedder, revision and snapshot commit, k,
                                             batch size, item text digests, vocabulary size and digest, the Parquet's
                                             table digest, device, dtype
```

`--out` is a [private output](runs.md#private-outputs): tags of your own profiles may quote their text. The inputs of
every dataset are checked before the embedder loads.

- `--split` derives one vocabulary at a time.
- After every 8,150 items embedded (163 blocks of 50), `tags` prints how many are done and the hours left.
- Item embeddings are checkpointed in `<out>/<dataset>/.work`, removed with the last vocabulary: a stopped job resumes,
  and a rerun with the same inputs keeps the files.
- `--tags` and `TagSet` refuse a Parquet that is not the table its .json names: delete it and derive it again.
- Other inputs or settings need another `--out` (both vocabularies need the same `--k`, embedder, batch size and
  `--items`).
- `--items catalogue` tags every item of a dataset directory's `catalogue` table (its item text must cover them), as
  `tune --negatives-from catalogue` needs.

Without `--profiles`, `tags` derives the published vocabularies again, not the published item tags, which came from
an earlier text rendering and tag rule (GPU numerics differ too): compare your own tags with your own tags.

## Tuning

`tune` fits every point of a grid on the train split, selects the best, fits it on the test split and reports it:

| Grid | Points | Values |
|---|---:|---|
| `cf-<cap>` | 154 | factors 10, 25, 50, 100, 250, 500, 1000; regularization 0.01, 0.1; alpha 0.4, 1, 4, 10, 40, 100, 400, 1000, 4000, 10000, 40000; 100 iterations |
| `cf_default-<cap>` | 1 | factors 100, regularization 0.01, alpha 1, 15 iterations |
| `mlp` | 160 | hidden (32), (64), (128), (64, 32); alpha 1e-4, 1e-3, 1e-2, 0.1, 1; negatives per positive 5, 10, 20, 50; popularity-weighted (T = 1.2) or uniform negatives |
| `popularity`, `tag_overlap` | 1 | no settings |

The cap is the number of pool interactions CF trains on: 100,000 and 1,000,000 by default (`--max-interactions`,
repeatable; `none` for the whole pool). `tune fit` fits one cap (1,000,000 by default). With the default caps, `tune
select` skips (with a note) a cap without results when the other cap has them. CF is the `clicks_1m` path of the
baselines: whole pool users in a seeded random order up to the cap, the evaluated users' history folded in. The MLP is
the benchmark's categorical MLP (learning rate 1e-3, at most 500 epochs, early stopping on 10%, both classes weighted
equally, one thread). Every fit uses `--seed` (0).

MLP training pairs, per user of the fit: its positives, then its negatives, drawn from the items table (or the
catalogue, with `--negatives-from catalogue`), never from the user's history or candidates. Two options of `tune
grid`, `tune fit` and `tune select` change the draw: with `--exclude-from-negatives interactions` only the user's
interactions (positives, and held-out interactions with `--heldout-positives`) are never negatives, so a negative
can be one of its candidates; `--shuffle-pairs` shuffles each user's pairs with the generator of the draw, which
changes the draws of the next users.

| Fit on | Users | Positives |
|---|---|---|
| train | train | history |
| test | train | history and positive candidates (with `--heldout-positives`: held-out interactions instead) |
| test | test | history (test labels are never read, but with `--exclude-from-negatives interactions --heldout-positives` a test candidate drawn as a negative is always a true one) |

### Options for a dataset directory

A [dataset directory](data.md#dataset-directories) built from source data can hold tables the benchmark does not
publish. These options read them, or change how CF fits. They go on `tune grid`, `tune fit` and `tune select`;
`tune grid` writes them into each fit command, and `tune select` names the options that differ from those of the
train results. Results with other options need another `--out`: `tune select` refuses to replace a selection of other
options.

| Option | Method | Does | Reads |
|---|---|---|---|
| `--cap-users table` | cf | trains on the pool users of the table instead of the seeded draw up to the cap | `train_caps/n_train_interactions-<cap>` |
| `--matrix-order sorted` | cf | matrix rows and columns sorted by id instead of first appearance (the order sets the random initialisation) | nothing |
| `--negatives-from catalogue` | mlp | draws negatives from the catalogue, weighted by its `popularity`; the item tags must tag it (`tags --items catalogue`) | `catalogue` |
| `--heldout-positives` | mlp | each split's held-out interactions are never negatives, and the train users' are positives of the test fit ([training pairs](#tuning)) | `heldout/<split>` |

### Selection

Per dataset and grid, the config with the highest mean NDCG@10 over all train users (per-user metrics, ties
averaged), ties to the first config in grid order; CF is selected separately per cap. `--metric` picks another
column. `tune grid` and `tune fit` take `--ties` ([tie modes](metrics.md#ties)); `tune select` and `tune collect`
use the tie mode of the results. A later `tune select` replaces the selection of the grid and dataset.

### Running a grid

- `tune grid` prints one `textprefbench tune fit` command per config, or with `--parts N` one per part of each grid
  and dataset. `--json` prints them as JSON objects with the `dataset`, `grid`, `argv` and the config or part. It
  checks `--out` and the inputs of every grid first (the cf grids need the pool: a rebuild as `--linked`, or a
  dataset directory that holds it; mlp with `--negatives-from catalogue` needs item tags of the whole catalogue).
- Each `tune fit` command writes its own result files and can run anywhere, in any order; a rerun keeps finished
  results (with `--save-predictions`, those whose predictions file is there).
- `tune select` refuses until every config has a result (`--partial`: selects among those present), then fits the
  chosen config on the test split.
- `tune collect` prints one table per metric (test means, train means in brackets). `--runs text_<name>=DIR` adds
  text runs. `--save` writes the rows in the shape of `reference_results.json` (`"rows": "study"`), each with how its
  config was chosen (`selection`) and its tie mode, which is one for all selections of `--out`.

```
<out>/<grid>/<dataset>/train/<config id>.json   one per config (--save-predictions: also <config id>.parquet)
<out>/<grid>/<dataset>/selected.json            the ranking on train and the chosen config
<out>/<grid>/<dataset>/test/<config id>.json    the chosen config on the test split, with its .parquet
```

`<grid>` is the method, plus `-<cap>` for CF (`cf-1000000`, `cf-all`) and `-seed<N>` for a `--seed` other than 0
(`mlp-seed123`), so that the grids of each seed keep their own selection in one `--out`. The test predictions name
users: `--out` is a [private output](runs.md#private-outputs).

| Field of a result file | Holds |
|---|---|
| `config`, `config_id`, `grid_index` | the grid point |
| `grid_sha256` | the grid: the method, the fixed values and the axes in their order (which set the grid indices and so break ties) |
| `inputs` | the digest of every table read; your own profiles and tags as `own:` digests |
| writer, embedder | the profiles' writer model and the tags' embedder |
| `ties` | the tie mode |
| `means`, `summary` | unrounded means; AUC, NDCG@10, MRR and Recall@10 with 95% intervals |
| software, CPU | of the fit |

Results with other inputs refuse to mix: `select` names the inputs that differ.
