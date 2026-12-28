"""Multi-LLM comparison on Amazon Movies & TV: CF win-rate grids with one curve per LLM.

  * llm: CF against the text model of each LLM. GPT-6-luna and GPT-5-mini have no CF sweep of their own and are paired
    with the one of the GPT-6.1-sol tree (same split; the script stops when a common user has other candidates).
  * mlp: CF against the categorical MLP trained on each LLM's tags, the test run selected in
    ``<tree>/test/all-selected-models-cf-train-interactions-1M_sel-ndcg-at-10/``.

Curves whose runs do not exist are skipped with a message. Each LLM has its own results tree,
``<root>/amazon_Movies_TV_<suffix>/``: the GPT-5 tree under ``--results-root``, the others under
``--multi-llm-results-root``.

    python paper/figures/multi_llm_winrate_figures.py [llm|mlp|both] [--out-dir DIR]
"""
import argparse
from pathlib import Path

import plot_cf_scaling_curve as scaling
from paper_tooling.pipeline import site_config
from paper_tooling.results import selected_runs

V_1M = "all-selected-models-cf-train-interactions-1M_sel-ndcg-at-10"
MLP_ROW = "Supervised Tabular (interaction_mlp)"  # of the selection's SUMMARY.md
PAPER_TREE = "amazon_Movies_TV_gpt-5"
SOL_TREE = "amazon_Movies_TV_gpt-6"
# label -> (tree with the CF sweep, tree with the LLM runs, LLM model name)
MODELS = {
    "GPT-5": (PAPER_TREE, PAPER_TREE, "azure/gpt-5"),
    "GPT-6.1-sol": (SOL_TREE, SOL_TREE, "bifrost/gpt-6.1-sol"),
    "GPT-6-astra": ("amazon_Movies_TV_gpt-6-astra", "amazon_Movies_TV_gpt-6-astra", "bifrost/gpt-6-astra"),
    "Claude Opus 5.5": ("amazon_Movies_TV_claude-opus-5-5", "amazon_Movies_TV_claude-opus-5-5",
                        "bifrost/claude-opus-5-5"),
    "GPT-6-luna": (SOL_TREE, "amazon_Movies_TV_gpt-6-luna", "bifrost/gpt-6-luna"),
    "GPT-5-mini": (SOL_TREE, "amazon_Movies_TV_gpt-5-mini", "bifrost/gpt-5-mini"),
}
VIEW = scaling.View("user_wise_ndcg_at_10", "test", "interactions")


def tree_path(tree: str, roots: tuple[Path, Path]) -> Path:
    """Directory of a results tree; `roots`: of `resolve_roots`."""
    return roots[0 if tree == PAPER_TREE else 1] / tree


def figure_entries(which: str, roots: tuple[Path, Path]) -> dict[str, tuple[Path, Path, str]]:
    """label -> (CF tree, LLM tree, baseline), the entries of `scaling.plot_entries`, of the llm or the mlp figure."""
    entries = {}
    for label, (cf, tree, model) in MODELS.items():
        path = tree_path(tree, roots)
        if which == "mlp":
            if (run := selected_runs(path / "test" / V_1M).get(MLP_ROW)) is None:
                print(f"[skip] {label}: no selected interaction_mlp test run in {path}")
                continue
            model = f"run:{run}"
        entries[label] = tree_path(cf, roots), path, model
    return entries


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The options shared by the multi-LLM scripts."""
    parser.add_argument("--results-root", type=Path, default=None,
                        help="Root that holds the GPT-5 tree (default: $PAPER_RESULTS_DIR).")
    parser.add_argument("--multi-llm-results-root", type=Path, default=None,
                        help="Root that holds the trees of the other LLMs (default: --results-root).")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory (default: <multi-LLM results root>/multi_llm).")


def resolve_roots(args: argparse.Namespace) -> tuple[tuple[Path, Path], Path]:
    """((--results-root, --multi-llm-results-root), --out-dir), absolute, the output directory made."""
    results_root = Path(args.results_root or site_config.results_dir()).expanduser().resolve()
    roots = results_root, Path(args.multi_llm_results_root or results_root).expanduser().resolve()
    out_dir = args.out_dir or roots[1] / "multi_llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    return roots, out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("which", nargs="?", choices=["llm", "mlp", "both"], default="both")
    add_arguments(parser)
    args = parser.parse_args()
    roots, out_dir = resolve_roots(args)
    suffix = f"x-{VIEW.axis}{scaling.selection_suffix(VIEW.selection)}"
    if args.which in ("llm", "both"):
        scaling.plot_entries(figure_entries("llm", roots), VIEW, out_dir / f"cf_winrate_grid_multi-model_{suffix}")
    if args.which in ("mlp", "both"):
        scaling.plot_entries(figure_entries("mlp", roots), VIEW, baseline="Categorical",
                             out_base=out_dir / f"cf_winrate_grid_multi-model_vs-categorical_{suffix}")


if __name__ == "__main__":
    main()
