# Differences from the original code

On this page, the original code is the code of the published numbers, which is not part of this repository. The code
here, on `main`, follows the same protocol on the `textprefbench` package, and some of its outputs differ. On the test
fixture, the two gave the same split, candidates, CF factors and scores, popularity scores and metrics of the eval
stats; `paper/tests/test_goodreads_eval_golden.py` keeps these candidates, scores and metrics fixed.

## By component

| Component | Original code | On `main` |
|---|---|---|
| Score of a reply | first `[[n]]` of the reply | the same for API models (the whole reply is the answer); a reply cut at the token limit gets no score, and after the last attempt the pair gets 0.5 |
| Request failures | up to three resends; unsupported parameters dropped | resent with growing waits, up to 12 calls, then left open for the next run ([when calls fail](../score-api.md#when-calls-fail)); no parameter dropped |
| Profiler inputs | whole; the API client cut the end of a prompt over the model's input limit | prompts over 100,000 tokens shortened in their longest parts ([long profiler inputs](../profiles.md#long-profiler-inputs)) |
| Profile tags | the first bracketed line of the reply, split on commas | the last bracketed list, unquoted and normalised (the benchmark's rule) |
| Profile text | the whole reply | the reply with invisible characters removed and a final JSON-quoted tag list written plainly |
| Profile failures | 4 requests, then the user was skipped without a count | the same 4 requests (`--attempts`); the users without a profile are reported |
| Scores | float32 probabilities | float64: the same ranking for integer scores ([text-model scores](#text-model-scores)) |
| Goodreads item text | not normalised (see [clean item text](#clean-item-text)) | the benchmark's clean text rules |
| Amazon item text | lists split into characters (see [Amazon product metadata](#amazon-product-metadata)), no clean text rules | lists parsed whole, the benchmark's clean text rules on every field (see [clean item text](#clean-item-text)) |
| Amazon reviews at one timestamp | of a user's reviews of one product at the same latest timestamp, the one DuckDB's parallel sort put first, which changes from run to run | the one with the most helpful votes, then by rating, title, text, asin and images: the same in every build, and the release's profiler inputs for every profiled user of the three Amazon datasets |
| Item tags | the whole catalogue | the whole catalogue with `--catalogue` (the job files set it), else the dataset's items; most similar tag first ([pipeline](pipeline.md)) |
| Tag features | vocabularies in set order | sorted |
| MLP | float32 sample weights, dense features | float64 weights, sparse features: close metrics, but pair scores up to 0.78 apart (mean within-user Spearman 0.91 and 0.96 on two datasets) |
| MLP training pairs | see [MLP training pairs](#mlp-training-pairs) | the paper's pairs for the draws of Table 1, other draws otherwise |
| MLP item features | tags of every catalogue item | the same with catalogue item tags; otherwise zero features outside the dataset's items |
| Collaborative filtering | unrated or repeated pool interactions stored as matrix cells | absent cells (the pools of the six datasets have neither, so nothing changes) |
| Collaborative filtering BLAS threads | the job's CPU count (8 or 16) | one (see [threads](#collaborative-filtering-threads)) |

Amazon reviews of one product at one timestamp that are not exact copies: 2 pairs in Movies & TV (they differ in
helpful votes only), 10 in Toys & Games and 1 in Digital Music, so the profiler input of one Movies & TV test user
changed between builds with the original code.

## Amazon product metadata

A parsing bug in the paper's runs split every Amazon product's categories, features and description into single
characters. It affects all Amazon results of the text model and the categorical model in the paper, through the
profiles (the profile writer saw the item texts), the scoring prompts and the item tags. Collaborative filtering,
popularity and random scores do not read item text. Item metadata was 3.4 times its clean token count on Movies & TV
and 9.6 times on Toys & Games. `main` parses these fields correctly, so new runs use clean metadata.

The Movies & TV experiments were run again with clean metadata in November 2026, with the same models, users,
candidates and labels, and new profiles and item tags (the fixed parser, without the benchmark's clean text rules that
`main` also applies). The clean runs are slightly worse (95% intervals over 985 users):

| Change on clean metadata | User-wise AUC | NDCG@10 |
|---|---|---|
| Text (GPT-5, zero-shot) | −0.0068 [−0.0097, −0.0039] | −0.0092 [−0.0153, −0.0032] |
| Categorical (MLP) | −0.0059 [−0.0095, −0.0022] | −0.0042 [−0.0122, +0.0040] |

No conclusion of the paper changed: no bold mark of Table 1 changed, no order between the text model, the MLP and the
ensembles flipped significantly (one ensemble pair swapped on MRR, p = 0.37), and no crossing point of text and
collaborative filtering moved by a factor of 1.5. One tie mark of the full results table changed (Recall@10). The
paper's Amazon results stay as published. The re-run does not bound Toys & Games, whose prompts were far more garbled,
or Digital Music.

## Order of tied scores

A user's 50 candidates often hold tied scores (a text model answers in tenths, popularity counts repeat). The paper's
ranking metrics took ties in the order of `numpy.argsort` in NumPy 2.3.5 on AVX2 CPUs, which depends on the row order
of the predictions. The package replays that order with any NumPy on any machine.

| Where | [Tie mode](../metrics.md#ties) |
|---|---|
| Tables and Fig. 5 | `numpy-2.3.5` |
| Per-user metrics of the runs, selection, Figs. 1 and 4 | `numpy-2.3.5-negated` |
| The benchmark (`textprefbench evaluate`) | `average`: the expectation over all orders of the tied items |

AUC uses average ranks for ties, so it is the same in every mode. `reproduce_paper.py --ties average` shows how much the
choice matters for the paper's tables: it ranks tied scores as the benchmark does. Runs whose predictions the archive
does not hold keep their stored means, which use the paper's order.

## Clean item text

Goodreads: the original code did not normalise the text, items without reviews had the line "Community User Reviews:
N/A (no reviews found).", and co-authors named "Unknown" were listed; `main` applies the benchmark's clean text rules,
leaves that line out, and leaves out authors named "Unknown" (the field says "Unknown" only when no author is left).
Amazon: `main` applies the clean text rules to every field, writes the brand's byline without "& 0 more" and empty
names, replaces a placeholder brand by the next source (details `brand`, then `store`), writes prices with two
decimals and leaves out placeholder descriptions.

## MLP training pairs

The positives are the profile items, and for the test split also every held-out interaction of the validation users.
The negatives are ceil(ratio × positives) per user, drawn from the whole catalogue with popularity weights, and the
pairs are shuffled per user.

| Pairs | Original code | On `main` |
|---|---|---|
| Table 1 (all six datasets) | made without `--exclude-eval-candidates` (`val_test_pairs_popularity_weighted_<n>x.pkl`) | the same pairs, row for row¹ |
| the step-1.5 job files | with `--exclude-eval-candidates`: a second draw (seed + 1) replaces the excluded candidates | an excluded candidate is never drawn: the same counts, other draws |
| the package's `tune` | | by default never one of the user's candidates, positives first: other draws; Table 1's with `--negatives-from catalogue --heldout-positives --exclude-from-negatives interactions --shuffle-pairs` |

¹ Up to the first user for whom too few items are left to draw from (the original code took them in order, without
a draw) or whose items left all have the same nonzero popularity (it drew those with weights); the draws of the later
users differ too. The pairs were compared with those of the original sampler and with the stored 5x files of Goodreads
History and Movies & TV.

To train on the pairs of Table 1 in the [pipeline](pipeline.md#job-order), drop `exclude_eval_candidates` from the
step-1.5 jobs and remove `_no-eval-candidates` from the `train_pairs` of the step-3 and step-4 MLP jobs
(`sed -i 's/_no-eval-candidates//' paper/scripts/jobs/$ds/[34]-*mlp*.json`).

## Text-model scores

A score of n becomes the probability n / 10. The original code stored it as float32 (0.699999988079071 for
7), `main` as float64 (0.7). For integer scores (the prompt asks for an integer from 0 to 10) the order and the ties
of a user's scores are the same, and so are the ranking metrics. The parser also accepts decimals: float32 gives 7 and
7.0000001 the same value, a tie, while float64 keeps them apart, so their ranking metrics can differ. `avg_confidence`
and `cross_entropy` differ from about the eighth digit.

## Fields of `eval_stats.json`

Fields that change (their values change only as described on this page):

| Field | Original code | On `main` |
|---|---|---|
| `user_profiles_path`, `eval_points_path` | present | gone; `dataset_dir` is new |
| `data_details` | the old split object (`class`, `prompting_params`, the split settings, id hashes and counts) | the dataset directory (`dataset`, `candidates_digest`, and `db_hash` and `user_ids_hash` from its tables); keeps `n_users`, `n_test_users` and `n_validation_users` (the CF scaling figures read them; pool users = `n_users` minus both), counted over the directory's pool and candidates, and adds `n_pool_users` |
| CF `model_kwargs` | holds `calculate_training_loss` | no longer holds it |
| CF `interactions_matrix_shape` | every user of the split (Goodreads History & Biography 130,606 rows at the 1M cap, Amazon Movies & TV 418,670) | the training users plus the split's users with a profile (130,592 and 418,660; users without a profile were never scored) |
| CF `data_details.n_profile_interactions_actual` | absent | the split's profile-interaction rows, rated or not, including items the model has no factors for (the fold-in uses the rated rows of items with factors); `paper/scripts/results/extract_pipeline_stats.py` adds it to the training pool, which also counts every row |
| MLP pairs file | `train_eval_points_path` | `train_pairs` (`paper/scripts/results/summarize_best_results.py` reads both) |
| Run log | | `<prefix>_eval.log` |
| API `api_stats.total_cost` | | null: the run folder keeps no prices; price the token totals beside it |
| API `api_history_path`, `_api_request_history.json` | present | gone: the run folder's `answers.jsonl` holds the replies (key, answer, finish reason, token counts) and `reasoning.jsonl` their reasoning, but not the requests |

To rebuild the messages sent for a pair, render them from the dataset directory of the run:

```python
from textprefbench.data import Benchmark
from textprefbench.llm import tasks

task = tasks.score_task(Benchmark("<dataset dir>"), "<dataset>", "<split>", max_users=None, shard=(0, 1),
                        linked=True, own_profiles=None, pairs=[("<user_id>", "<item_id>")])
messages = task.chat(task.keys()[0])   # [system, user]
```

## Collaborative filtering threads

Collaborative filtering scores depend on the CPU and the number of BLAS threads. implicit's float32 ALS runs through
OpenBLAS, whose AVX2 kernels (AMD EPYC 7662) and AVX-512 kernels (Intel Xeon, AMD EPYC 9654) give slightly different
factors; the thread count matters with the AVX2 kernels (in Y^T Y) and, from about 200 factors, with both (in the
conjugate-gradient step). The paper's jobs ran BLAS on the job's 8 or 16 CPUs; `main` uses one thread, so its fits and
scores do not depend on the machine's thread settings (implicit's own `threads` changes only the speed). We refit the
five paper CF runs of Goodreads History & Biography and of Amazon Movies & TV (100K and 1M caps with default and tuned
settings, and the tuned run on the full pool) on both CPU classes, with one BLAS thread and with 8 or 16:

| Runs | CPU class of the paper's run | `main` gives the stored scores (to 1e-6) on that class |
|---|---|---|
| Amazon, the four capped runs | AVX-512 | yes |
| Amazon, tuned on the full pool | AVX2 (EPYC 7662) | yes |
| Goodreads, 100K tuned | AVX-512 | yes |
| Goodreads, 100K and 1M default (100 factors) | AVX2 (EPYC 7662) | no: they need the paper's 8 BLAS threads |
| Goodreads, 1M and full-pool tuned (250 factors) | AVX-512 | no: they need the paper's 8 BLAS threads |

Where `main` does not reproduce a run, on the other CPU class or on the paper's class with one BLAS thread, a score
moved by up to 0.03 (Goodreads; 0.022 for the two default runs on an EPYC 7662) or 0.12 (Amazon, 100K default), and
no metric of the compared reruns moved by more than 0.0007.

## Prompts

The scoring and profiler prompts, headers and questions are byte-equal to the original code's. Rendered prompts differ
only in the item and review text, which `main` renders as the benchmark does (`textprefbench.text.render`). Besides the
rules in the table, the order changes: the benchmark cleans a review or description before it cuts it to its length limit
(10,000 and 5,000 characters) and before it joins its lines, and it cleans each Amazon description entry on its own;
the original code cut and joined the raw text. The test prompts of two datasets rebuilt on `main`, against earlier
runs:

- Goodreads History & Biography, against the paper's requests (same profiles): 46,650 of the 49,300 messages are
  byte-equal and 2,640 differ only by the clean rules. Of the other 10, 6 leave out a co-author named "Unknown" and 4
  (one item) differ only in the spaces of one review.
- Amazon Movies & TV, against the requests of the clean re-run above (fixed parser, no clean rules, other profiles):
  3,052 of its 33,489 item texts are byte-equal and 29,767 differ only by the clean rules (mostly the brand byline, entities
  and markup in reviews, and one-decimal prices). Of the other 670, 506 differ in the spaces of the description and
  150 in a description or review cut at its limit (3 in both), 16 in a placeholder description (".", "nan", "n/a")
  that the benchmark leaves out, and 1 in a brand "Unknown" replaced by the next source.
