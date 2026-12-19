"""Read a local copy of the benchmark: candidate pairs, prompts, score parser and metrics.

The prompts, the parser and the metrics are not reimplemented here. They are imported from the copy itself
(`baselines/text_llm.py`, `baselines/common.py`, `evaluate.py`), so they always match the benchmark version in use.
"""
import hashlib
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .settings import InputError

PAIR = ["user_id", "item_id"]


class Benchmark:
    def __init__(self, root: str | Path, linked: str | Path | None = None):
        """`root`: the downloaded benchmark. `linked`: a local rebuild with the items' original text and reviews."""
        self.root = Path(root).resolve()
        self.linked = Path(linked).resolve() if linked else None
        if not (self.root / "baselines" / "text_llm.py").is_file():
            raise InputError(f"{self.root} is not a copy of the benchmark (no baselines/text_llm.py)")
        sys.path.insert(0, str(self.root))
        keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # leave the download as it is
        try:
            self.text_llm = importlib.import_module("baselines.text_llm")
        finally:
            sys.dont_write_bytecode = keep
        if Path(self.text_llm.ROOT).resolve() != self.root:
            raise RuntimeError("one process can read only one copy of the benchmark")
        self.datasets = list(self.text_llm.DATASETS)
        self.parse_score = self.text_llm.parse_score

    def manifest_sha256(self) -> str:
        return hashlib.sha256((self.root / "MANIFEST.json").read_bytes()).hexdigest()

    def candidates(self, dataset: str, split: str, max_users: int | None = None) -> pd.DataFrame:
        """Candidate pairs with labels, in file order (grouped by user). `max_users` takes the benchmark's own sample:
        its first 100 test users are those of the published GPT-6 Luna rows."""
        pairs = self.text_llm.read(dataset, "candidates", split)
        if max_users is not None:
            profiles = self.text_llm.read(dataset, "profiles", split)
            order = np.load(self.root / "linking" / "keys" / dataset / f"user_order_{split}.npy", allow_pickle=False)
            sample = np.random.RandomState(0).permutation(profiles.user_id.to_numpy()[order])[:max_users]
            pairs = pairs[pairs.user_id.isin(sample)]
        return pairs.reset_index(drop=True)

    def pairs(self, dataset: str, split: str, max_users: int | None, shards: int) -> pd.DataFrame:
        """Candidate pairs without labels, and the shard of each: the n-th user belongs to shard n modulo `shards`."""
        pairs = self.candidates(dataset, split, max_users)[PAIR]
        numbers, users = pd.factorize(pairs.user_id)
        if shards > len(users):
            raise InputError(f"{dataset}: {shards} shards for {len(users)} users; use at most one shard per user")
        return pairs.assign(shard=numbers % shards)

    def requests(self, dataset: str, split: str, max_users: int | None = None, shard: tuple[int, int] = (0, 1)):
        """(pairs without labels, one chat per pair). `shard` (i, n) keeps every n-th user, starting from the i-th."""
        index, count = shard
        pairs = self.pairs(dataset, split, max_users, count)
        pairs = pairs[pairs.shard == index][PAIR].reset_index(drop=True)
        profiles = self.text_llm.read(dataset, "profiles", split).set_index("user_id").profile_text
        items = self.text_llm.load_items(dataset, self.linked)
        system = self.text_llm.PROMPTS[dataset.split("_")[0]][0]
        chats = [[{"role": "system", "content": system},
                  {"role": "user", "content": self.text_llm.user_message(dataset, profiles[user], items[item])}]
                 for user, item in pairs.itertuples(index=False)]
        return pairs, chats

    def metrics(self, candidates: pd.DataFrame, scores) -> dict:
        """Mean AUC, NDCG@10 and MRR over users with 95% intervals, exactly as in the published results."""
        return self.text_llm.summarise(candidates, scores)
