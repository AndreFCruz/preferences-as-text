# Multi-LLM comparison (appendix)

For the supplementary plot, use the [archived win rates](reproduce.md).

## New runs

Repeat [steps 1 to 4](../pipeline.md#job-order) for Movies & TV. Start with `scripts/jobs/amazon_Movies_TV_gpt-5/`. Set the model and update the generated file paths for each run. Each model needs a separate results directory.

| LLM | Tree | `model_name` |
|---|---|---|
| GPT-5 | `amazon_Movies_TV_gpt-5` | `azure/gpt-5` |
| GPT-6.1-sol | `amazon_Movies_TV_gpt-6` | `bifrost/gpt-6.1-sol` |
| GPT-6-astra | `amazon_Movies_TV_gpt-6-astra` | `bifrost/gpt-6-astra` |
| Claude Opus 5.5 | `amazon_Movies_TV_claude-opus-5-5` | `bifrost/claude-opus-5-5` |
| GPT-6-luna | `amazon_Movies_TV_gpt-6-luna` | `bifrost/gpt-6-luna` |
| GPT-5-mini | `amazon_Movies_TV_gpt-5-mini` | `bifrost/gpt-5-mini` |

- GPT-6-luna and GPT-5-mini share the CF sweep of GPT-6.1-sol.
- The `bifrost/` prefix selects an OpenAI-compatible gateway. Set `BIFROST_API_BASE` and `BIFROST_KEY` or use a LiteLLM model available through your provider.
- Profile generation and scoring incur API charges. Check your provider's prices first.

## Summaries

Run these commands after [model selection](../pipeline.md#selection). They read the full result trees and their selection summaries.

```bash
python scripts/analysis/multi_llm_winrate_figures.py llm
python scripts/analysis/multi_llm_metrics.py --split test
python scripts/analysis/multi_llm_winrate_inputs.py
```

Use `--results-root` for the GPT-5 results, `--multi-llm-results-root` for other models and `--out-dir` for outputs.
