"""Golden test of the Goodreads evaluation script on a tiny fixture DB.

Runs the real ``GoodreadsDB`` split (``construct_eval_data_split`` + ``initialize_users_split``) and
``run_evaluation`` of ``scripts/run_goodreads_interactions_eval.py`` on the fixture DB of
``tests/_goodreads_fixtures.py`` for collaborative filtering (with and without a cap on the training interactions)
and the popularity baseline, and compares eval stats, output file names and predictions with the recorded golden.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest

import _goodreads_fixtures as fx

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = REPO_ROOT / "tests" / "golden" / "goodreads_eval_default_path.json"
# implicit's ALS runs in float32 through OpenBLAS, and its outputs depend on which CPU kernels OpenBLAS picks
# (AVX-512 or AVX2: scores differ by up to 1e-4 and the tiny fixture's rankings, AUC and cross-entropy shift), not
# on the thread count. The base golden holds the AVX-512 values; the Haswell file holds the AVX2 values of the leaves
# that differ.
GOLDEN_HASWELL_PATH = REPO_ROOT / "tests" / "golden" / "goodreads_eval_default_path.openblas-haswell.json"
GOLDEN_BY_BLAS_KERNEL: dict[tuple[str, str], Path | None] = {
    ("openblas", "SkylakeX"): None,  # the base golden as is
    ("openblas", "Haswell"): GOLDEN_HASWELL_PATH,
    ("openblas", "Zen"): GOLDEN_HASWELL_PATH,  # OpenBLAS runs its Haswell kernels on AMD Zen
}
# Outputs of the CF scenarios that come from the ALS factors (all other leaves are kernel-independent).
ALS_OUTPUTS = {("eval_stats", "eval_metrics"), ("eval_stats", "user_wise_metrics"),
               ("predictions", "score"), ("predictions", "confidence"), ("predictions", "class_pred")}
# The popularity scores are min-max scaled float32 np.log1p values of the item counts, and float32 log1p is not
# the same on every platform (numpy calls libm's log1pf, or its SVML kernel on AVX-512 CPUs). The golden holds the
# values of glibc 2.35, whose log1p(6) is one float32 ulp above the correctly rounded value; other platforms return
# the correctly rounded one, which moves scores by up to 1.8e-7 and the cross-entropy by 7e-9 relative. The leaves
# of the popularity run computed from these scores are therefore compared to 1e-6 (about 8 float32 eps; one ulp on
# each of the fixture's ten log1p values moves a score by at most 5.4e-7 and a per-user cross-entropy by at most
# 8.1e-7; two ulps on each would exceed it). Its rank-based leaves and class_pred stay exact, as do all leaves of
# the other runs.
# What this gives up: a change of the popularity scoring from float32 to float64 (scores move by up to 1.9e-7) is
# not caught for this run. What it does not cover: the first test user has three candidates whose score is
# exactly 0.5 (counts min 3, max 8, candidate 5), so a one-ulp change of log1p(3), log1p(5) or log1p(8) would
# flip class_pred[9, 10, 12] and the accuracy leaves, which are compared exactly.
POPULARITY_LOG1P_OUTPUTS = re.compile(
    r"\.eval_stats\.(eval_metrics|user_wise_metrics\[\d+\])\.(avg_confidence|cross_entropy)$"
    r"|\.predictions\.(score|confidence)\[\d+\]$")
FLOAT32_TOLERANCE = 1e-6
CF = "collaborative_filtering_baseline"
SEED = fx.SPLIT_KWARGS["seed"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def assert_same(actual: Any, expected: Any, path: str = "", *, float32_leaves: re.Pattern[str] | None = None) -> None:
    """Equal structure and key order; floats to 1e-9 relative (numpy/pandas versions differ in the last bits),
    or to ``FLOAT32_TOLERANCE`` for the float leaves whose path matches ``float32_leaves``."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert list(actual.keys()) == list(expected.keys()), f"{path}: keys {list(actual)} != {list(expected)}"
        for k in expected:
            assert_same(actual[k], expected[k], f"{path}.{k}", float32_leaves=float32_leaves)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_same(a, e, f"{path}[{i}]", float32_leaves=float32_leaves)
    elif isinstance(expected, float) and not isinstance(actual, bool):
        if float32_leaves is not None and float32_leaves.search(path):
            assert actual == pytest.approx(expected, rel=FLOAT32_TOLERANCE, abs=FLOAT32_TOLERANCE), path
        else:
            assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12), path
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def log1p_outputs(run: dict[str, Any]) -> re.Pattern[str] | None:
    """The float32-precision leaves of a collected run: those of the popularity run (see above), else none."""
    is_popularity = run["eval_stats"]["classifier_details"]["class_name"] == "PopularityClassifier"
    return POPULARITY_LOG1P_OUTPUTS if is_popularity else None


def blas_kernels() -> set[tuple[str, str]]:
    """(library, CPU kernel) of every BLAS loaded in this process (numpy's and scipy's OpenBLAS)."""
    from threadpoolctl import threadpool_info

    return {(i.get("internal_api"), i.get("architecture")) for i in threadpool_info() if i.get("user_api") == "blas"}


def golden_for_blas_kernels(kernels: set[tuple[str, str]]) -> dict[str, Any] | None:
    """The golden for these BLAS kernels (base plus that kernel's overrides); None if not recorded."""
    variants = {GOLDEN_BY_BLAS_KERNEL.get(k, "unknown") for k in kernels}
    if len(variants) != 1 or "unknown" in variants:
        return None
    golden = json.loads(GOLDEN_PATH.read_text())
    variant = variants.pop()
    if variant is not None:
        for path, value in json.loads(variant.read_text())["overrides"]:
            parent = golden
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = value
    return golden


def without_als_outputs(run: dict[str, Any]) -> dict[str, Any]:
    """A collected run without the leaves computed from the ALS factors (only CF runs have them)."""
    out = json.loads(json.dumps(run))
    if out["eval_stats"]["classifier_details"]["class_name"] == "CollaborativeFilteringClassifier":
        for section, key in ALS_OUTPUTS:
            out[section].pop(key)
    return out


# ---------------------------------------------------------------------------
# Fixtures (module scope: the DB, profiles and runs are built once)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def env(tmp_path_factory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("goodreads_eval")
    default_runs = fx.run_default_scenarios(root)   # also writes the eval-point pickles
    return {"root": root, "db_path": root / "fixture.db", "default_runs": default_runs}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGolden:
    def test_runs_match_golden(self, env):
        """Eval stats (key order, details, data_details, hashes), file names and predictions equal the golden for
        the BLAS kernel in use (the popularity run's float32 leaves to ``FLOAT32_TOLERANCE``, the platform's log1p
        being part of them). With a kernel no golden was recorded for, everything except the ALS outputs is
        still compared; the test then fails on GitHub Actions (CI must compare them all) and is skipped
        elsewhere (e.g. Accelerate on macOS)."""
        kernels = blas_kernels()
        golden = golden_for_blas_kernels(kernels)
        if golden is None:
            base = json.loads(GOLDEN_PATH.read_text())
            assert list(env["default_runs"]) == list(base)
            for name, expected in base.items():
                assert_same(without_als_outputs(env["default_runs"][name]), without_als_outputs(expected), name,
                            float32_leaves=log1p_outputs(expected))
            msg = (f"no golden ALS outputs for BLAS kernels {sorted(kernels)} (recorded: "
                   f"{sorted(GOLDEN_BY_BLAS_KERNEL)}); all other leaves matched")
            if os.environ.get("GITHUB_ACTIONS") == "true":
                pytest.fail(f"{msg}; record a golden for this kernel (see {GOLDEN_HASWELL_PATH.name})")
            pytest.skip(msg)
        assert list(env["default_runs"]) == list(golden)
        for name, expected in golden.items():
            assert_same(env["default_runs"][name], expected, name, float32_leaves=log1p_outputs(expected))

    def test_log1p_tolerance_covers_only_popularity_float32_leaves(self):
        """The popularity cross-entropy under a correctly rounded float32 log1p matches the golden; a 1e-5 change
        of it does not, nor does the same difference where the pattern is not applied, nor a 1e-7 change of a
        rank-based leaf."""
        golden = json.loads(GOLDEN_PATH.read_text())
        assert [name for name, run in golden.items() if log1p_outputs(run)] == ["pop_test_full"]
        metrics = golden["pop_test_full"]["eval_stats"]["eval_metrics"]
        assert metrics["cross_entropy"] == 4.604462044686079
        correctly_rounded = {**metrics, "cross_entropy": 4.6044620109101135}
        path = "pop_test_full.eval_stats.eval_metrics"
        assert_same(correctly_rounded, metrics, path, float32_leaves=POPULARITY_LOG1P_OUTPUTS)
        with pytest.raises(AssertionError):     # the same difference where the pattern is not applied
            assert_same(correctly_rounded, metrics, path)
        with pytest.raises(AssertionError):
            assert_same({**metrics, "cross_entropy": 4.604462044686079 * (1 + 1e-5)}, metrics, path,
                        float32_leaves=POPULARITY_LOG1P_OUTPUTS)
        for leaf in ("accuracy", "auc", "user_wise_precision_at_10", "user_wise_accuracy", "user_wise_auc"):
            assert not POPULARITY_LOG1P_OUTPUTS.search(f"{path}.{leaf}"), leaf
            with pytest.raises(AssertionError):     # rank-based leaves keep the 1e-9 comparison
                assert_same({**metrics, leaf: metrics[leaf] * (1 + 1e-7)}, metrics, path,
                            float32_leaves=POPULARITY_LOG1P_OUTPUTS)
        assert not POPULARITY_LOG1P_OUTPUTS.search("pop_test_full.predictions.class_pred[0]")
        # The per-user and per-prediction branches of the pattern, on the golden's own leaves: a float32-ulp-sized
        # change is accepted there, a 1e-5 one is not, and without the pattern neither is.
        run = golden["pop_test_full"]
        user = run["eval_stats"]["user_wise_metrics"][0]
        cases = [("pop_test_full.eval_stats.user_wise_metrics[0]", user, "cross_entropy"),
                 ("pop_test_full.eval_stats.user_wise_metrics[0]", user, "avg_confidence"),
                 ("pop_test_full.predictions", run["predictions"], "score"),
                 ("pop_test_full.predictions", run["predictions"], "confidence")]
        for case_path, node, leaf in cases:
            value = node[leaf]
            index = next(i for i, v in enumerate(value) if v) if isinstance(value, list) else None

            def changed(by: float) -> dict[str, Any]:
                if index is None:
                    return {**node, leaf: value + by}
                return {**node, leaf: [v + by if i == index else v for i, v in enumerate(value)]}
            assert_same(changed(2e-7), node, case_path, float32_leaves=POPULARITY_LOG1P_OUTPUTS)
            for by, pattern in ((2e-7, None), (1e-5, POPULARITY_LOG1P_OUTPUTS)):
                with pytest.raises(AssertionError):
                    assert_same(changed(by), node, case_path, float32_leaves=pattern)

    def test_kernel_golden_overrides_only_als_outputs(self):
        """The Haswell golden changes only float ALS outputs of CF scenarios, each to a different value."""
        base = json.loads(GOLDEN_PATH.read_text())
        doc = json.loads(GOLDEN_HASWELL_PATH.read_text())
        assert doc["openblas_cores"] == [k for (_, k), v in GOLDEN_BY_BLAS_KERNEL.items() if v == GOLDEN_HASWELL_PATH]
        assert len(doc["overrides"]) == doc["n_overrides"] > 0
        assert len({json.dumps(p) for p, _ in doc["overrides"]}) == len(doc["overrides"])
        for path, value in doc["overrides"]:
            run = base[path[0]]
            assert run["eval_stats"]["classifier_details"]["class_name"] == "CollaborativeFilteringClassifier", path
            assert tuple(path[1:3]) in ALS_OUTPUTS, path
            old = run
            for key in path[1:]:
                old = old[key]
            assert isinstance(old, float) and isinstance(value, float) and value != old, path

    def test_runs_write_three_files_each(self, env):
        for name, run in env["default_runs"].items():
            suffixes = sorted(f.split("_validation_")[-1].split("_test_")[-1] for f in run["files"])
            assert suffixes == ["eval_stats.json", "goodreads_user_interactions_eval.log", "predictions.csv"], name

    def test_uncapped_split_records_no_train_counts(self, env):
        split = fx.construct_split(env["db_path"])
        split.initialize_users_split()
        assert "n_train_interactions_actual" not in split.details
        capped = fx.construct_split(env["db_path"], n_train_interactions=150)
        capped.initialize_users_split()
        assert capped.details["n_train_interactions"] == 150
        assert capped.details["n_train_interactions_actual"] >= 150


def test_main_cli_plumbs_the_flags(env, tmp_path, monkeypatch):
    """``main()`` with the flags of a job file (keys -> --flags, eval_params -> repeated --eval-params) writes the
    eval stats of the golden's capped validation run."""
    import logging

    import run_goodreads_interactions_eval as script

    argv = ["run_goodreads_interactions_eval.py", "--model-name", CF, "--db-path", str(env["db_path"]),
            "--interactions-table", fx.INTERACTIONS_TABLE, "--books-table", fx.BOOKS_TABLE,
            "--n-test-users", "4", "--n-validation-users", "4", "--test-frac", "0.1", "--validation-frac", "0.1",
            "--seed", str(SEED), "--eval-split", "validation", "--results-dir", str(tmp_path),
            "--user-profiles-path", str(env["root"] / "profiles_validation.json"),
            "--eval-points-path", str(env["root"] / "ep_validation.pkl"), "--batch-size", "100",
            "--n-train-interactions", "150"]
    for k, v in fx.EVAL_PARAMS.items():
        argv += ["--eval-params", f"{k}={v}"]
    monkeypatch.setattr("sys.argv", argv)
    root_logger = logging.getLogger()
    handlers = list(root_logger.handlers)
    try:
        script.main()
    finally:
        for h in list(root_logger.handlers):
            if h not in handlers:
                root_logger.removeHandler(h)
                h.close()
    stats = json.loads(next(tmp_path.glob("*_eval_stats.json")).read_text())
    expected = env["default_runs"]["cf_val_cap150"]["eval_stats"]
    assert stats["data_details"] == expected["data_details"]
    assert stats["data_details"]["n_train_interactions"] == 150
    assert stats["data_details"]["n_train_interactions_actual"] >= 150
    assert stats["classifier_details"] == json.loads(json.dumps(expected["classifier_details"]))
    assert stats["eval_metrics"] == pytest.approx(expected["eval_metrics"], rel=1e-9, abs=1e-12)
    assert sorted(p.name.split("_validation_")[-1] for p in tmp_path.iterdir()) == [
        "eval_stats.json", "goodreads_user_interactions_eval.log", "predictions.csv"]
