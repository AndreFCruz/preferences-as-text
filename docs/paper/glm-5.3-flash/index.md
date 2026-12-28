# Example: GLM-5.3-Flash

The paper's experiments, run with the open-weight model GLM-5.3-Flash on local GPUs. The model wrote the profiles of all
11,907 users and scored all 297,434 test pairs, with the steps of
[Run the pipeline with any model](../index.md#run-the-pipeline-with-any-model).

As that page explains, the run uses the benchmark's candidate lists and averages tied scores, so its values are not directly
comparable with those of the paper.

## Results

NDCG@10 on the test users, with the number of training interactions of collaborative filtering (CF):

| Method | Toys & Games | Movies & TV | Music | History | Fantasy | Thriller |
|---|---:|---:|---:|---:|---:|---:|
| Text (GLM-5.3-Flash) | 0.586 | 0.595 | 0.718 | 0.507 | 0.500 | 0.507 |
| Categorical (MLP on tags) | 0.568 | 0.563 | 0.640 | 0.473 | 0.469 | 0.487 |
| Interactions (CF), 100K | 0.240 | 0.275 | 0.255 | 0.383 | 0.416 | 0.415 |
| Interactions (CF), 1M | 0.405 | 0.467 | 0.433 | 0.494 | 0.520 | 0.539 |
| Interactions (CF), 3M | 0.480 | 0.544 | 0.543 | 0.527 | 0.546 | 0.566 |
| Interactions (CF), 10M | 0.537 | 0.573 | 0.547 |  | 0.551 |  |
| Popularity | 0.199 | 0.192 | 0.195 | 0.220 | 0.225 | 0.210 |

Where a dataset has fewer training interactions than the row says, the fit uses all of them: 12.3M in Toys & Games, 5.1M in
Movies & TV, 4.4M in Fantasy, 3.1M in Music, 2.4M in History and 2.3M in Thriller. The 10M fits of the last two would repeat
those at 3M and were left out.

CF reaches the average NDCG@10 of the text model at about 750K training interactions on Goodreads. On Amazon it stays below
the text model at every size measured; extending the curve puts the crossover at about 12M.

| File | Content |
|---|---|
| [`table1.tex`](table1.tex) | Table 1 |
| [`full-results.tex`](full-results.tex) | the full results table, with the ensembles |
| [`results.json`](results.json) | every method and training size: four metrics with 95% intervals, and the selected settings (the output of `tune collect`) |

## Main figures

**Fig. 1.** Ranking quality as the number of training interactions grows.

![NDCG@10 of CF by number of training interactions, against the text model, on Amazon and Goodreads](fig1.png)

**Fig. 4.** How often CF beats the text model for a user. Dashed lines extend the curves beyond the data.

![Win rate of CF over the text model by number of training interactions, for four metrics](fig4.png)

**Fig. 5.** Ensembles of text, tags and interactions, with CF at 1M training interactions.

![NDCG@10 of the ensembles on the six datasets](fig5.png)

![NDCG@10 of the ensembles on the six datasets, in two rows](fig5-wide.png)

## Appendix figures

**Cold and warm users**: NDCG@10, MRR, ROC AUC and Recall@10.

![NDCG@10 of cold and warm users](cold-warm-ndcg.png)

![MRR of cold and warm users](cold-warm-mrr.png)

![ROC AUC of cold and warm users](cold-warm-auc.png)

![Recall@10 of cold and warm users](cold-warm-recall.png)

**Profile length**: NDCG@10 by number of interactions in the profile.

![NDCG@10 by number of profile interactions](profile-length.png)

**Item popularity** by number of interactions in the profile, on the train split.

![Mean item popularity by number of profile interactions](popularity.png)

**CF tuning**: NDCG@10 on the train split at the largest training size.

![NDCG@10 by number of factors and confidence weight](cf-tuning.png)

The paper's other plot compares six language models, so it has no version for one model.

## How it was run

| | |
|---|---|
| Model | `zai-org/GLM-5.3-Flash` with the package's settings: reasoning effort `max`, temperature 1, up to 32,768 output tokens; vLLM 0.34.0 on 4 B200 GPUs per job (a small part of the scores on 8 H100) |
| Profiles | up to 100,000 prompt tokens; the inputs of 109 users were shortened to fit |
| Scores | all pairs scored, with 3,103 requests sent again after an invalid answer |
| Tags | five per item, Qwen3-Embedding-8B |
| Reference methods | the paper's grids, seed 0: 154 CF configurations at each training size, 160 of the MLP |
| Cost | [What it takes](../index.md#what-it-takes) |

The profiles, scores and tags were made with an earlier development version of the package, and the reference methods, figures
and tables with the version in this repository. Profiles and scores are sampled, so a new run gives slightly different
values.
