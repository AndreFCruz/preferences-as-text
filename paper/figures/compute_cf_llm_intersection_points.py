#!/usr/bin/env python3
"""Tabulate where the CF curve of each dataset, and the mean curve of each family, meets the GPT-5 text model (in CF
training interactions, test split) for every reporting and selection metric, with the inputs of each crossing.

The curves and crossings are those of Fig. 1 (``paper/figures/plot_cf_scaling_curve.py``).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import plot_cf_scaling_curve as scaling
from paper_tooling.metrics import USER_WISE_METRICS
from paper_tooling.pipeline import site_config

SELECTION_METRICS = ("user_wise_auc", "user_wise_ndcg_at_10")
HEADERS = {"dataset": ["LLM", "CF max", "CF max @ n", "Max obs. n", "Crossing n", "Kind"],
           "family": ["Mean LLM", "Agg. CF max", "Agg. CF max @ n", "Agg. n range", "Crossing n", "Kind"]}

PREAMBLE = """# CF ↔ gpt-5 LLM intersection points (number of CF train interactions)

For each of the six active datasets, this document reports the number of CF training interactions at which the \
val-best Collaborative Filtering configuration matches the gpt-5 LLM on the **test** split, for every combination of:

- **Reporting metric** ({n_reporting}): {reporting}
- **Selection metric** ({n_selection}): {selection}

Crossings are computed by `crossing` in `paper/figures/plot_cf_scaling_curve.py` via piecewise-linear interpolation in \
log-n space across the val-best CF runs.

The two bold rows at the bottom of each table — **Amazon (avg)** and **Goodreads (avg)** — match the bold star markers \
on the hero plots: per-family CF curves are averaged on a common log-x grid (`mean_curve`, restricted to the x-range \
where all three datasets have data) and the mean LLM value is the arithmetic mean of the three per-dataset gpt-5 \
values. The crossing is then interpolated/extrapolated on the aggregated curve — not an average of the three \
per-dataset crossings.

**Cell-marker key:**
- `45K` / `2.3M` — *interpolated*: the observed CF curve crosses the LLM target between two measured anchors.
- `45K*` — *extrapolated*: the observed CF curve maxes below the LLM target; the value is the log-n projection of the \
final observed segment.
- `n/a` — extrapolation undefined (last observed segment is flat or decreasing).
- `no LLM` / `no CF runs` — required input missing.
"""
DATASET_APPENDIX = """
---

## Appendix: per-dataset detail

For each dataset, the rows enumerate every (selection metric, reporting metric) combo and show the inputs to the \
crossing computation: the gpt-5 LLM test value being targeted, the CF maximum observed on test, the n at which that \
max occurs, the largest n with a CF run, and the resulting crossing n with its kind.
"""
FAMILY_APPENDIX = """
## Appendix: per-family detail (hero-plot star markers)

Inputs feeding the **Amazon (avg)** / **Goodreads (avg)** rows. The aggregated x-range is the common log-x window \
across the three datasets (no extrapolation into a region only some datasets cover).
"""


def crossings(results_root: Path, metric: str, selection: str) -> dict[str, tuple[scaling.Curve, float | None]]:
    """title -> (CF curve, LLM value): the six datasets by folder, then the two family means of Fig. 1."""
    view = scaling.View(selection, "test", "interactions")
    trees = [results_root / name for name in scaling.DATASETS]
    rows = {tree.name: (scaling.cf_curve(tree, metric, view), scaling.llm_value(tree, metric)) for tree in trees}
    for family in scaling.FAMILY_COLORS:
        members = [row for name, row in rows.items() if name.startswith(f"{family}_")]
        llms = [llm for _, llm in members if llm is not None]
        rows[family] = (scaling.mean_curve([curve for curve, _ in members]), float(np.mean(llms)) if llms else None)
    return rows


def main_cell(curve: scaling.Curve, llm: float | None) -> str:
    if llm is None:
        return "no LLM"
    if not len(curve[0]):
        return "no CF runs"
    if (found := scaling.crossing(*curve, llm)) is None:
        return "n/a"
    return scaling.format_n(round(found[0])) + ("\\*" if found[1] == "extrapolated" else "")


def detail_cells(curve: scaling.Curve, llm: float | None, family: bool) -> list[str]:
    xs, ys = curve
    found = None if llm is None else scaling.crossing(xs, ys, llm)
    ns = [scaling.format_n(round(x)) for x in xs]
    observed = "—" if not ns else f"{ns[0]}–{ns[-1]}" if family else ns[-1]
    return ["—" if llm is None else f"{llm:.4f}", f"{ys.max():.4f}" if ns else "—", ns[ys.argmax()] if ns else "—",
            observed, *(("—", "—") if found is None else (scaling.format_n(round(found[0])), found[1]))]


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(cells) + " |" for cells in [headers, ["---"] * len(headers), *rows]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output", type=Path, default=Path("out/crossovers.md"),
                    help="output Markdown file (default: %(default)s)")
    ap.add_argument("--results-root", type=Path, default=None, help="default: the repository's results/")
    args = ap.parse_args()
    results_root = args.results_root or site_config.results_dir()

    grid = {}
    for selection in SELECTION_METRICS:
        for metric in USER_WISE_METRICS:
            print(f"  computing report={metric} select={selection} ...", flush=True)
            grid[selection, metric] = crossings(results_root, metric, selection)
    labels = {name: label for name, (label, _) in scaling.DATASETS.items()}
    families = {family: f"{family.capitalize()} (avg)" for family in scaling.FAMILY_COLORS}

    def names(metrics) -> str:
        return ", ".join(USER_WISE_METRICS[metric].label for metric in metrics)

    document = [PREAMBLE.format(n_reporting=len(USER_WISE_METRICS), reporting=names(USER_WISE_METRICS),
                                n_selection=len(SELECTION_METRICS), selection=names(SELECTION_METRICS))]
    for selection in SELECTION_METRICS:
        rows = [[label] + [main_cell(*grid[selection, metric][name]) for metric in USER_WISE_METRICS]
                for name, label in [*labels.items(), *((f, f"**{label}**") for f, label in families.items())]]
        table = md_table(["Dataset"] + [USER_WISE_METRICS[metric].label for metric in USER_WISE_METRICS], rows)
        print(f"\n## Selection metric: {USER_WISE_METRICS[selection].label}\n{table}")
        document += [f"\n## Selection metric: {USER_WISE_METRICS[selection].label} (`{selection}`)\n", table]

    def detail(name: str, kind: str) -> str:
        return md_table(["Sel. metric", "Reporting metric", *HEADERS[kind]],
                        [[USER_WISE_METRICS[selection].label, USER_WISE_METRICS[metric].label,
                          *detail_cells(*rows[name], family=kind == "family")]
                         for (selection, metric), rows in grid.items()])

    document.append(DATASET_APPENDIX)
    for name, label in labels.items():
        document += [f"### {label} (`{name}`)\n", detail(name, "dataset")]
    document.append(FAMILY_APPENDIX)
    for family, label in families.items():
        members = ", ".join(label for name, label in labels.items() if name.startswith(family))
        document += [f"### {label} — averaged over: {members}\n", detail(family, "family")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(document).rstrip() + "\n")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
