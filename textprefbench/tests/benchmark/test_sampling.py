"""Sampling on the real download equals the benchmark's script."""
import hashlib
import json

import _hf_baselines
import pandas as pd
import pytest

from textprefbench import datasets

pytestmark = pytest.mark.benchmark
SIZES = (1, 5, 100, None)
# The digest of the (user_id, item_id) rows of baselines/text_llm.py with canned scores (--stub, no network).
STUB_ROWS = """
for dataset, split, n in cases:
    path = folder / f"{dataset}-{split}-{n}.csv"
    with contextlib.redirect_stdout(io.StringIO()):
        module.main([dataset, "--split", split, "--max-users", str(n), "--stub", "--out", str(path)])
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)[["user_id", "item_id"]].values.tolist()
    out[f"{dataset}/{split}/{n}"] = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
"""


def pairs_digest(frame: pd.DataFrame) -> str:
    rows = [list(map(str, row)) for row in frame.itertuples(index=False)]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def test_matches_hf_script(bench, tmp_path):
    """baselines/text_llm.py itself (--stub) picks the pairs of `candidates(max_users=n)`, in the same order."""
    cases = [(dataset, split, n or "all") for dataset in datasets.DATASETS for split in datasets.SPLITS for n in SIZES]
    hf = _hf_baselines.run_text_llm(bench, tmp_path, STUB_ROWS, cases)
    assert len(hf) == len(cases)
    for dataset, split, n in cases:
        ours = bench.candidates(dataset, split, max_users=None if n == "all" else n)[["user_id", "item_id"]]
        assert pairs_digest(ours) == hf[f"{dataset}/{split}/{n}"], (dataset, split, n)
