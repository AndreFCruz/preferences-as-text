"""Inputs and plotted data of the multi-LLM win-rate grids (``multi_llm_winrate_figures.py``, same selection code).

Writes to the output directory:

  multi_llm_winrate_inputs.csv        one row per (figure, model, metric, role, n): the predictions CSV used, its
                                      path relative to its results root, size and md5
  multi_llm_winrate_curves.csv        the plotted win-rates: figure, model, metric, n_train_interactions, win_rate,
                                      n_users
  multi_llm_winrate_cf_sweeps.csv.gz  one row per CF eval_stats in every CF tree used (validation + test): config,
                                      actual_n and the four aggregate metrics, i.e. the complete input of the
                                      per-n validation selection

Results are only read: no metric cache is written into run directories.

    python paper/figures/multi_llm_winrate_inputs.py [--results-root DIR] [--multi-llm-results-root DIR]
"""
import argparse
import functools
import hashlib
import json
from pathlib import Path

import pandas as pd

import multi_llm_winrate_figures as W
from paper_tooling.results import load_aggregate_metric

P = W.scaling
P.load_aggregate_metric = functools.partial(load_aggregate_metric, write_cache=False)


def collect(roots: tuple[Path, Path]) -> tuple[pd.DataFrame, pd.DataFrame, set[Path]]:
    """(the input files, the win-rates, the CF trees) of both figures."""
    rows, curves, cf_trees = [], [], set()
    for figure, which in (("vs-llm", "llm"), ("vs-categorical", "mlp")):
        for label, (cf_tree, base_tree, baseline) in W.figure_entries(which, roots).items():
            cf_trees.add(cf_tree)
            if (found := P.winrate_inputs(cf_tree, base_tree, baseline, W.VIEW)) is None:
                continue
            cf_csvs, base_csv = found
            for metric in P.WINRATE_METRICS:
                key = dict(figure=figure, model=label, metric=metric)
                rows.append(dict(key, role="text", n_train_interactions="", tree=base_tree, path=base_csv))
                for n, csv in cf_csvs.items():
                    rows.append(dict(key, role="cf", n_train_interactions=n, tree=cf_tree, path=csv))
                    rate, n_users = P.winrate(csv, base_csv, metric)
                    curves.append(dict(key, n_train_interactions=n, win_rate=round(rate, 6), n_users=n_users))
                print(f"[ok]   {figure:15s} {label:16s} {metric:24s} {len(cf_csvs)} CF points")
    return pd.DataFrame(rows), pd.DataFrame(curves), cf_trees


def relative_path(path: Path, roots: tuple[Path, ...]) -> str:
    """Keep local parent directories out of exported filenames."""
    for root in roots:
        if path.is_relative_to(root):
            return str(path.relative_to(root))
    return str(Path(*path.parts[-2:]))


def annotate(inputs: pd.DataFrame, roots: tuple[Path, Path]) -> pd.DataFrame:
    info = {}
    for path in inputs.path.unique():
        real = path.resolve()
        info[path] = dict(real_path=relative_path(real, roots), size_bytes=real.stat().st_size,
                          md5=hashlib.md5(real.read_bytes()).hexdigest())
    result = inputs.join(pd.DataFrame.from_dict(info, orient="index"), on="path")
    result["path"] = [relative_path(path, roots) for path in result.path]
    result["tree"] = [tree.name for tree in result.tree]
    return result


def cf_sweeps(cf_trees: set[Path]) -> pd.DataFrame:
    rows = []
    for tree in sorted(cf_trees):
        for split in ("validation", "test"):
            runs = P.read_runs(tree / split, P.CF_RUNS)
            for path, run in runs.items():
                if run is None:
                    continue
                details, model = run["data_details"], run["classifier_details"]
                rows.append(dict(
                    tree=tree.name, split=split, run=str(path.parent.relative_to(tree / split)),
                    real_dir=relative_path(path.resolve().parent, (tree.resolve().parent,)),
                    actual_n=P.training_size(details, W.VIEW.axis), pool=P.pool_size(details),
                    fingerprint=P.fingerprint(model), model_kwargs=json.dumps(model["model_kwargs"], sort_keys=True),
                    **{metric: P.load_aggregate_metric(path, run, metric) for metric in P.WINRATE_METRICS}))
            print(f"[sweep] {tree.name:35s} {split:10s} {len(runs)} CF runs")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    W.add_arguments(ap)
    roots, out_dir = W.resolve_roots(ap.parse_args())
    inputs, curves, cf_trees = collect(roots)
    inputs = annotate(inputs, roots)
    inputs.to_csv(out_dir / "multi_llm_winrate_inputs.csv", index=False)
    curves.to_csv(out_dir / "multi_llm_winrate_curves.csv", index=False)
    print(f"inputs: {inputs.real_path.nunique()} distinct files")
    sweeps = cf_sweeps(cf_trees)
    sweeps.to_csv(out_dir / "multi_llm_winrate_cf_sweeps.csv.gz", index=False)
    print(f"wrote {out_dir}/multi_llm_winrate_{{inputs,curves}}.csv and "
          f"multi_llm_winrate_cf_sweeps.csv.gz ({len(sweeps)} CF runs)")


if __name__ == "__main__":
    main()
