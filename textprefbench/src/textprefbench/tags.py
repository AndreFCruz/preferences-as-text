"""Item tags by embedding similarity to a profile-tag vocabulary ([tags] extra), as the paper tagged items: item
texts (queries, with a prompt) and a split's profile tags (no prompt) embedded with Qwen3-Embedding-8B, each item
getting the k tags most similar by cosine. `derive` writes them for own (or the published) profiles as
`<out>/<ds>/item_tags-<split>.parquet` with its provenance; `TagSet` reads such a folder (pyarrow only).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from textprefbench import datasets, fileio, identity
from textprefbench._version import __version__
from textprefbench.errors import InputError, check_int, names, require, say
from textprefbench.text import prompts

if TYPE_CHECKING:
    import pyarrow as pa

    from textprefbench.data import Benchmark
    from textprefbench.llm.profiles import ProfileSet

EMBEDDER = "Qwen/Qwen3-Embedding-8B"
EMBEDDER_REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"  # the revision the release's item tags used
K = 5  # tags per item, as the paper (its tag scripts' default) and the benchmark's item_tags
BATCH_SIZE = 50  # items per embedding block and tags per batch, as the paper (10 for its mystery-thriller-crime run)
ENCODE_BATCH = 32  # texts per forward pass inside a block: sentence-transformers' default, as the paper's item passes
CHUNK = 8192  # items per checkpoint file of a derive (rounded down to whole blocks)
FORMAT = 1  # of item_tags-<split>.json
_BLOCK = 1024  # item rows per similarity block (1024 x 10,000 tags: 80 MB)
# The identity keys both vocabularies of one tag set share: a model is selected on train and tested on test, so the
# items must be described the same way in both.
SHARED_SETTINGS = ("format", "k", "n_items", "embedder", "embedder_revision", "embedder_commit", "batch_size",
                   "encode_batch", "query_prompt", "item_text", "items", "catalogue")
_WORK = ".work"  # the folder of a derive's checkpoints
COLUMNS = ("item_id", "vocabulary", "tags")  # of an item tags table and of its digest
_VERSIONS = ("torch", "transformers", "sentence-transformers", "numpy")  # recorded in a derive's provenance
ITEM_SETS = ("items", "catalogue")  # the items a derive tags: those of the items table, or of the catalogue table


@dataclass(frozen=True)
class Embedder:
    """A sentence-transformers model (or anything with its `encode`) and what names it in provenance: `name` (a
    Hugging Face id or a folder), the requested `revision` and the snapshot `commit` (None for a local folder)."""

    model: Any
    name: str
    revision: str | None = None
    commit: str | None = None

    @property
    def device(self) -> str:
        return str(getattr(self.model, "device", "unknown"))

    @property
    def dtype(self) -> str:
        dtype = getattr(self.model, "dtype", None)
        if dtype is None and hasattr(self.model, "parameters"):
            dtype = next(iter(self.model.parameters()), None)
            dtype = getattr(dtype, "dtype", None)
        return str(dtype)


def load_embedder(name: str = EMBEDDER, *, revision: str | None = None, device: str | None = None):
    """A SentenceTransformer (`device` None: the library's choice). Turns off torch's cuDNN attention first: with
    cuDNN 9 on B200 GPUs it fails on long batches of Qwen3-Embedding-8B ("No valid execution plans built"); the
    flash and memory-efficient kernels give the same results."""
    sentence_transformers = require("sentence_transformers", "tags")
    torch = require("torch", "tags")
    try:
        torch.backends.cuda.enable_cudnn_sdp(False)
    except AttributeError:  # torch builds without the switch
        pass
    return sentence_transformers.SentenceTransformer(name, revision=revision, device=device)


def default_revision(name: str) -> str | None:
    """The revision of the release's item tags for EMBEDDER; None (the latest) for any other model."""
    return EMBEDDER_REVISION if name == EMBEDDER else None


def describe_embedder(name: str = EMBEDDER, *, revision: str | None = None) -> Embedder:
    """The Embedder `open_embedder` would give, without loading the model (`model` None; `commit` from the Hugging
    Face cache, None for a local folder or an uncached model). `revision` None: `default_revision` ("main": the
    latest). A local folder takes no revision."""
    if Path(name).is_dir():
        if revision is not None:
            raise InputError(f"--embedder {name} is a folder, which has no revision: leave out --embedder-revision "
                             "(revision= in Python)")
        return Embedder(None, str(Path(name).resolve()))
    revision = revision or default_revision(name)
    return Embedder(None, name, revision, _snapshot_commit(name, revision))


def open_embedder(name: str = EMBEDDER, *, revision: str | None = None, device: str | None = None) -> Embedder:
    """`load_embedder`, with what names the model and the snapshot commit it loaded (`describe_embedder`)."""
    model = load_embedder(name, revision=describe_embedder(name, revision=revision).revision, device=device)
    return replace(describe_embedder(name, revision=revision), model=model)  # the load may have fetched the commit


def _snapshot_commit(name: str, revision: str | None) -> str | None:
    """The commit of the cached snapshot of `name` at `revision` (the folder name under snapshots/)."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    found = try_to_load_from_cache(name, "config.json", revision=revision)
    if isinstance(found, str) and Path(found).parent.parent.name == "snapshots":
        return Path(found).parent.name
    return None


def embed(model, texts: Sequence[str], *, prompt: str | None = None, batch_size: int = 32) -> np.ndarray:
    """Unit-norm embeddings, one float32 row per text; `prompt` is prepended to every text (item queries only)."""
    vectors = model.encode(list(texts), prompt=prompt, batch_size=batch_size, show_progress_bar=False,
                           normalize_embeddings=True, convert_to_numpy=True)
    return np.asarray(vectors, dtype=np.float32)


def match_tags(item_embeddings: np.ndarray, vocabulary: Sequence[str], tag_embeddings: np.ndarray,
               k: int = K) -> list[list[str]]:
    """Per item row, the `k` tags of the sorted unique `vocabulary` most similar by cosine, most similar first, ties
    in vocabulary order (all tags when the vocabulary has fewer than k)."""
    k = min(check_int(k, "k", minimum=1), len(vocabulary))
    tags = _unit(tag_embeddings)
    labels = np.asarray(vocabulary, dtype=object)
    out: list[list[str]] = []
    for start in range(0, len(item_embeddings), _BLOCK):  # float64 one block at a time: the item matrix can be GBs
        similarity = _unit(item_embeddings[start:start + _BLOCK]) @ tags.T
        # the k-th largest similarity of each row; every tag at least as similar is a candidate (ties included)
        threshold = -np.partition(-similarity, k - 1, axis=1)[:, k - 1]
        for row, limit in zip(similarity, threshold):
            candidates = np.flatnonzero(row >= limit)
            best = candidates[np.argsort(-row[candidates], kind="stable")[:k]]
            out.append(labels[best].tolist())
    return out


# --- the categorical representation of own profiles -----------------------------------------------------------


def vocabulary(profiles: pd.DataFrame, *, where: str = "given") -> list[str]:
    """The sorted distinct tags of a profiles table (its `tags` lists): a split's tag vocabulary. InputError if there
    are none; `where` (such as "amazon_movies_tv (train)") names the table in it."""
    found = {tag for tags in profiles.tags for tag in tags}
    if not found:
        raise InputError(f"the profiles of {where} have no tags: write profiles with tag lists first")
    return sorted(found)


def tag_texts(bench: Benchmark, dataset: str, items: Sequence[str] | None = None) -> pd.Series:
    """item_id -> the text the paper embedded to tag the item (`render.tag_text`), for every item of the items
    table (or of `items`), in its order: from `item_text` and, for Amazon, `item_metadata.text_concise` (a link
    output or a dataset directory that holds them)."""
    from textprefbench.text import render

    source = datasets.source_of(dataset)
    items = bench.items(dataset).item_id.tolist() if items is None else list(items)
    text = bench.item_text(dataset)
    concise = (bench.item_metadata(dataset, ["text_concise"]).set_index("item_id").text_concise
               if source == "amazon" else None)
    for name, values in (("item_text", text), ("item_metadata", concise)):
        if values is not None and (missing := [item for item in items if item not in values.index][:1]):
            fix = (f"rebuild the link output with {datasets.link_command('items', dataset, bench.linked)}"
                   if bench.linked is not None else f"use a dataset directory whose {name} holds every item to tag")
            raise InputError(f"{dataset}: item {missing[0]} has no {name}: {fix}")
    texts = [render.tag_text(source, text[item], None if concise is None else concise[item]) for item in items]
    if empty := sum(not value.strip() for value in texts):
        raise InputError(f"{dataset}: {empty} items have an empty tag text")
    return pd.Series(texts, index=pd.Index(items, name="item_id", dtype=object), name="tag_text", dtype=object)


def embed_items(embedder: Embedder, texts: Sequence[str], *, prompt: str, batch_size: int = BATCH_SIZE,
                work: Path | None = None, label: str = "") -> np.ndarray:
    """Item embeddings (float32 rows, unit norm): one `encode` call per block of `batch_size` texts, ENCODE_BATCH
    per pass, as in the paper (whose database order gave other blocks). With `work`, each chunk of whole blocks is
    saved there, named by the digest of its texts and of the embedder's settings, so a stopped job resumes. Each
    chunk embedded says on stderr, after `label`, how many texts are done and the hours left at the rate so far."""
    per_chunk = max(1, CHUNK // batch_size) * batch_size
    settings = [embedder.name, embedder.revision, embedder.commit, embedder.device, embedder.dtype, prompt, batch_size,
                ENCODE_BATCH]
    out, started, embedded = [], time.monotonic(), 0
    for start in range(0, len(texts), per_chunk):
        chunk = list(texts[start:start + per_chunk])
        key = hashlib.sha256(identity.canonical_json([*settings, chunk])).hexdigest()[:16]
        path = None if work is None else Path(work) / f"emb-{key}.npy"
        if path is not None and path.is_file():
            out.append(np.load(path))
            continue
        vectors = np.concatenate([embed(embedder.model, chunk[at:at + batch_size], prompt=prompt,
                                        batch_size=ENCODE_BATCH) for at in range(0, len(chunk), batch_size)])
        if path is not None:
            fileio.write_atomic(path, lambda temporary: _save_array(temporary, vectors))
        out.append(vectors)
        embedded += len(chunk)
        left = (len(texts) - start - len(chunk)) * (time.monotonic() - started) / embedded / 3600
        say(f"{label}: {start + len(chunk):,} of {len(texts):,} item texts embedded, {left:.1f} h left")
    return np.concatenate(out)


def _save_array(path: Path, vectors: np.ndarray) -> None:
    with open(path, "wb") as file:  # a file, not a path: np.save would append .npy
        np.save(file, vectors)


def item_tag_table(bench: Benchmark, dataset: str, embedder: Embedder, *, profiles: ProfileSet | None = None,
                   splits: Sequence[str] = datasets.SPLITS, k: int = K, batch_size: int = BATCH_SIZE,
                   allow_missing: bool = False, items: Sequence[str] | None = None) -> dict[str, pd.DataFrame]:
    """split -> item_id, vocabulary, tags: every item of the items table (or of `items`), sorted by item_id, with its
    k most similar tags of the split's vocabulary (of own `profiles`, which must cover every user unless
    `allow_missing`, else the published ones). Items are embedded once (`embed_items`)."""
    texts = tag_texts(bench, dataset, items).sort_index()
    words = {split: split_vocabulary(bench, dataset, split, profiles, allow_missing)[0] for split in _splits(splits)}
    return _match(dataset, embedder, texts, words, check_int(k, "k", minimum=1), batch_size)


def _match(dataset: str, embedder: Embedder, texts: pd.Series, words: dict[str, list[str]], k: int,
           batch_size: int, work: Path | None = None) -> dict[str, pd.DataFrame]:
    """`item_tag_table` from the tag texts sorted by item_id and split -> its vocabulary."""
    prompt = prompts.TAG_QUERY[datasets.source_of(dataset)]
    items = embed_items(embedder, texts.tolist(), prompt=prompt, batch_size=batch_size, work=work, label=dataset)
    return {split: _tag_frame(split, texts.index, match_tags(
        items, vocab, embed(embedder.model, vocab, batch_size=batch_size), k=k)) for split, vocab in words.items()}


def derive(bench: Benchmark, dataset: str, out: Path, embedder: Embedder, *, profiles: ProfileSet | None = None,
           splits: Sequence[str] = datasets.SPLITS, k: int = K, batch_size: int = BATCH_SIZE,
           allow_missing: bool = False, steal: bool = False, items: str = "items") -> list[Path]:
    """Write `<out>/<ds>/item_tags-<split>.parquet` (item_id, vocabulary, tags) and its provenance `.json` (with the
    table digest) for `splits`, tagging the items of `items` (ITEM_SETS: the items table, or the catalogue table of
    a dataset directory that has one); returns the Parquet paths. A split already there is kept; other inputs or
    settings than those of the folder are an InputError ("use another --out"). Embeddings are checkpointed in
    `<out>/<ds>/.work`, removed once both vocabularies are written. One writer per dataset folder (a lock; `steal`:
    of a job that is gone). Tags of own profiles may quote private text: new folders are 0700, the tables 0600."""
    from textprefbench.llm.store import ShardLock

    texts, wanted, words = _plan(bench, dataset, out, embedder, profiles, splits, k, batch_size, allow_missing, items)
    paths = {split: tags_path(out, dataset, split) for split in _splits(splits)}
    for split, path in paths.items():
        if split not in wanted:
            say(f"{dataset} ({split}): item tags already in {path}")
    if not wanted:
        return list(paths.values())
    folder, started = Path(out) / dataset, time.monotonic()
    fileio.make_private_dirs(folder)
    with ShardLock(folder, steal=steal):
        say(f"{dataset}: embedding {len(texts):,} item texts, matching the tags of {', '.join(wanted)}")
        tables = _match(dataset, embedder, texts, words, k, batch_size, folder / _WORK)
        for split, frame in tables.items():
            arrow = datasets.to_arrow(frame, "item_tags", where=str(paths[split]))
            fileio.write_table_private(arrow, paths[split])
            fileio.write_json_atomic(paths[split].with_suffix(".json"), {  # last: a split without it is derived again
                **wanted[split], "table": identity.table_digest(arrow), "version": __version__,
                "versions": fileio.package_versions(_VERSIONS), "device": embedder.device,
                "dtype": embedder.dtype, "seconds": round(time.monotonic() - started, 1)})
        if all(tags_path(out, dataset, split).is_file() for split in datasets.SPLITS):
            shutil.rmtree(folder / _WORK, ignore_errors=True)
    return list(paths.values())


def pending(bench: Benchmark, dataset: str, out: Path, embedder: Embedder, *, profiles: ProfileSet | None = None,
            splits: Sequence[str] = datasets.SPLITS, k: int = K, batch_size: int = BATCH_SIZE,
            allow_missing: bool = False, items: str = "items") -> list[str]:
    """The splits `derive` would still write under `out`, after its checks: for a call before the (long) load of the
    model (`embedder` may be `describe_embedder`'s, without a model)."""
    return list(_plan(bench, dataset, out, embedder, profiles, splits, k, batch_size, allow_missing, items)[1])


def _plan(bench: Benchmark, dataset: str, out: Path, embedder: Embedder, profiles: ProfileSet | None,
          splits: Sequence[str], k: int, batch_size: int, allow_missing: bool,
          items: str) -> tuple[pd.Series, dict[str, dict], dict[str, list[str]]]:
    """(the tag texts sorted by item_id, split -> its provenance, split -> its vocabulary) of the splits to derive:
    those of `splits` not in `out` yet. InputError if a split in `out` has other inputs or settings than these, or,
    for one not asked for, other SHARED_SETTINGS (an embedder commit not known before the load is not compared)."""
    from textprefbench.link.tables import check_locations

    check_locations(bench, out)
    k, batch_size = check_int(k, "k", minimum=1), check_int(batch_size, "batch_size", minimum=1)
    texts = tag_texts(bench, dataset, tag_items(bench, dataset, items)).sort_index()
    wanted, words = {}, {}
    for split in _splits(splits):
        words[split], inputs = split_vocabulary(bench, dataset, split, profiles, allow_missing)
        wanted[split] = _identity(bench, dataset, split, embedder, texts, words[split], inputs, k, batch_size)
        if items != "items":
            wanted[split].update(items=items, catalogue=bench.input_digest(dataset, "catalogue", "items"))
    unknown = {"embedder_commit"} if embedder.commit is None else set()
    shared = next(iter(wanted.values()))
    for split in datasets.SPLITS:
        path = tags_path(out, dataset, split)
        saved = fileio.read_json(path.with_suffix(".json")) if path.is_file() else None
        if not isinstance(saved, dict):
            continue  # missing, or stopped before its .json
        current = wanted.pop(split, None)
        if differ := identity.differing(saved, current or shared, {*(current or ()), *SHARED_SETTINGS} - unknown):
            raise InputError(f"{path} holds item tags of other inputs or settings ({', '.join(differ)} differ; both "
                             "vocabularies of a tag set need the same settings): use another --out")
    return texts, wanted, {split: words[split] for split in wanted}


def tag_items(bench: Benchmark, dataset: str, items: str = "items") -> list[str] | None:
    """The item ids a derive of `items` (ITEM_SETS) tags: None for the items table (`tag_texts`' default), the
    catalogue table's ids for "catalogue"."""
    if items not in ITEM_SETS:
        raise InputError(f"unknown item set {items!r}: use {' or '.join(ITEM_SETS)}")
    return None if items == "items" else bench.table(dataset, "catalogue", "items", columns=["item_id"]
                                                     ).item_id.tolist()


def _tag_frame(split: str, item_ids: Sequence[str], tag_lists: Sequence) -> pd.DataFrame:
    """The item_tags table layout: item_id, vocabulary (= `split`), tags, all of object dtype."""
    return pd.DataFrame({"item_id": np.asarray(item_ids, dtype=object),
                         "vocabulary": pd.Series([split] * len(tag_lists), dtype=object),
                         "tags": pd.Series(list(tag_lists), dtype=object)})


def tags_path(root: Path, dataset: str, split: str) -> Path:
    """Where a tag set keeps the item tags of one vocabulary: <root>/<dataset>/item_tags-<split>.parquet."""
    return Path(root) / dataset / f"item_tags-{split}.parquet"


class TagSet(datasets.TableFolder):
    """Item tags to use instead of the published ones: a `textprefbench tags --out` folder, holding per dataset
    `item_tags-<split>.parquet` (item_id unique, vocabulary = the split, tags: lists of text) and its provenance
    `item_tags-<split>.json`, which every reader checks against the table; other columns are left out, of the table
    and of its digest. Files are read once while they stay the same (`fileio.content_key`)."""

    refusal = "--tags {root} is not a folder: pass the --out of `textprefbench tags`"

    def item_tags(self, dataset: str, vocabulary: str) -> pd.Series:
        """item_id -> list of tags of one vocabulary, in file order (sorted by item_id)."""
        arrow = self._load(dataset, vocabulary)[0]
        return pd.Series(arrow.column("tags").to_pylist(), name="tags", dtype=object,
                         index=pd.Index(arrow.column("item_id").to_pylist(), name="item_id", dtype=object))

    def table(self, dataset: str) -> pd.DataFrame:
        """item_id, vocabulary, tags of both vocabularies, sorted by (item_id, vocabulary): the benchmark's item_tags
        table."""
        frames = [_tag_frame(split, tags.index, tags.tolist())
                  for split in datasets.SPLITS for tags in [self.item_tags(dataset, split)]]
        return pd.concat(frames, ignore_index=True).sort_values(["item_id", "vocabulary"], ignore_index=True)

    def digest(self, dataset: str, vocabulary: str) -> str:
        """The table digest of one vocabulary's file: what a result records as its item tags."""
        return self._load(dataset, vocabulary)[1]

    def provenance(self, dataset: str, vocabulary: str) -> dict:
        """item_tags-<split>.json: the inputs, the embedder and the settings of the derive."""
        return self._load(dataset, vocabulary)[2]

    def _load(self, dataset: str, vocabulary: str) -> tuple[pa.Table, str, dict]:
        """(the table, its digest, its provenance) of one vocabulary, for every reader: InputError unless the
        provenance describes the table (its `table` digest)."""
        datasets.check_split(vocabulary, "vocabulary")
        path = tags_path(self.root, dataset, vocabulary)
        arrow, digest = self._table(
            (dataset, vocabulary), path, lambda path: _read_tags(path, vocabulary),
            lambda: (f"{self.root} has no {path.relative_to(self.root)}: derive it with `textprefbench tags --linked "
                     f"DIR --profiles DIR --dataset {dataset} --split {vocabulary} --out {self.root}`, with the "
                     "--profiles of the other item tags in this folder (none for the published profiles)"))
        meta = path.with_suffix(".json")
        provenance = fileio.read_json(meta)
        if not isinstance(provenance, dict) or provenance.get("table") != digest:
            raise InputError(f"{meta} is missing or describes another table than {path.name}: delete {path.name} and "
                             "derive it again with `textprefbench tags`")
        return arrow, digest, provenance


def _read_tags(path: Path, vocabulary: str) -> pa.Table:
    """The COLUMNS of the item tags file `path`, checked (`datasets.check_own`, then one vocabulary)."""
    import pyarrow.compute as pc

    arrow = datasets.read_own(path, "derive it again")
    datasets.check_own(arrow, path, "item_tags", what="an item tags table", empty="rows")
    if pc.unique(arrow.column("vocabulary")).to_pylist() != [vocabulary]:
        raise InputError(f"{path}: every row must be of vocabulary {vocabulary}")
    return arrow.select(list(COLUMNS))


def _splits(splits: Sequence[str]) -> list[str]:
    chosen = names(splits, "splits")
    if not chosen or any(split not in datasets.SPLITS for split in chosen):
        raise InputError(f"unknown splits {chosen or splits!r}: use {' and/or '.join(datasets.SPLITS)}")
    return chosen


def split_vocabulary(bench: Benchmark, dataset: str, split: str, profiles: ProfileSet | None = None,
                     allow_missing: bool = False) -> tuple[list[str], dict]:
    """(the split's vocabulary, what defines it: `profile_inputs`): of own `profiles` (`check_users` first) or the
    published ones."""
    inputs = profile_inputs(bench, dataset, split, profiles, allow_missing)
    table = bench.profiles(dataset, split, own=profiles)
    return vocabulary(table, where=f"{dataset} ({split})"), inputs


def profiles_digest(bench: Benchmark, dataset: str, split: str, profiles: ProfileSet | None = None) -> str:
    """What names a split's profiles in provenance: "own:" + the digest of own `profiles`, else the digest of the
    published table."""
    if profiles is None:
        return bench.input_digest(dataset, "profiles", split)
    return "own:" + profiles.digest(dataset, split)


def profile_inputs(bench: Benchmark, dataset: str, split: str, profiles: ProfileSet | None = None,
                   allow_missing: bool = False) -> dict:
    """{"profiles": `profiles_digest`, "writer_model", "missing_profiles": the number of users without an own
    profile} of a split's profiles: own `profiles` (`check_users` first) or the published ones."""
    if profiles is None:
        table = bench.profiles(dataset, split)
        return {"profiles": profiles_digest(bench, dataset, split),
                "writer_model": table.writer_model.iloc[0] if len(table) else None, "missing_profiles": 0}
    from textprefbench.llm.profiles import check_users

    missing = check_users(profiles, bench, dataset, split, allow_missing=allow_missing)
    return {"profiles": profiles_digest(bench, dataset, split, profiles),
            "writer_model": profiles.writer_model(dataset, split), "missing_profiles": len(missing)}


def _identity(bench: Benchmark, dataset: str, split: str, embedder: Embedder, texts: pd.Series, words: list[str],
              inputs: dict, k: int, batch_size: int) -> dict:
    """The provenance of a derive that defines it (what a rerun compares), as JSON values (as read back)."""
    source = datasets.source_of(dataset)
    found = {"format": FORMAT, "dataset": dataset, "split": split, "k": int(k), "n_items": len(texts),
             "embedder": embedder.name, "embedder_revision": embedder.revision, "embedder_commit": embedder.commit,
             "batch_size": int(batch_size), "encode_batch": ENCODE_BATCH,
             "query_prompt": "sha256:" + _sha256(prompts.TAG_QUERY[source]),
             "item_text": {"rule": ("text_full" if source == "goodreads"
                                    else "text_concise and the first 3 community reviews of text_full"),
                           "item_text": bench.input_digest(dataset, "item_text", "items"),
                           "item_metadata": (bench.input_digest(dataset, "item_metadata", "items")
                                             if source == "amazon" else None),
                           "texts_sha256": hashlib.sha256(identity.canonical_json(texts.tolist())).hexdigest()},
             **inputs, "vocabulary": {"size": len(words),
                                      "sha256": hashlib.sha256(identity.canonical_json(words)).hexdigest()}}
    return json.loads(json.dumps(found))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _unit(rows: np.ndarray) -> np.ndarray:
    """`rows` scaled to unit norm, as float64; InputError for a row that is not finite or all zeros."""
    rows = np.asarray(rows, dtype=np.float64)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not (np.isfinite(norms) & (norms > 0)).all():
        raise InputError("an embedding is not finite or all zeros: its cosine similarity is undefined")
    return rows / norms
