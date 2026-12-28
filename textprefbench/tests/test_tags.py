"""The tag matcher with a fake embedder (order, ties, prompts), own item tags (derive, checkpoints) and TagSet."""
import inspect
import json
import os

import fakes
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeEmbedder

from textprefbench import data, datasets, identity, tags
from textprefbench.errors import InputError, MissingExtra
from textprefbench.llm.profiles import ProfileSet
from textprefbench.text import prompts, render


def test_match_most_similar_first_and_ties_in_vocabulary_order():
    vocabulary = ["a", "b", "c", "d"]
    tag_vectors = np.array([[1, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    items = np.array([[1, 0.1], [0, 2], [3, 3]], dtype=float)
    matched = tags.match_tags(items, vocabulary, tag_vectors, k=3)
    assert matched[0] == ["a", "c", "d"]  # a and c tie (same vector): vocabulary order
    assert matched[1][:2] == ["b", "d"]
    assert matched[2][0] == "d"
    assert tags.match_tags(items, vocabulary, tag_vectors, k=10)[0] == ["a", "c", "d", "b"]  # all four
    similarity = (items / np.linalg.norm(items, axis=1, keepdims=True)) @ (
        tag_vectors / np.linalg.norm(tag_vectors, axis=1, keepdims=True)).T
    for row, best in zip(similarity, tags.match_tags(items, vocabulary, tag_vectors, k=4)):
        expected = [vocabulary[k] for k in np.argsort(-row, kind="stable")]
        assert best == expected
    assert tags.K == 5 and tags.BATCH_SIZE == 50 and tags.ENCODE_BATCH == 32  # the paper's
    for function in (tags.match_tags, tags.item_tag_table, tags.derive):
        assert inspect.signature(function).parameters["k"].default == tags.K


def test_match_blocks_give_the_same_result(monkeypatch):
    rng = np.random.RandomState(0)
    vocabulary = [f"t{k:03d}" for k in range(40)]
    items, tag_vectors = rng.standard_normal((50, 8)), rng.standard_normal((40, 8))
    whole = tags.match_tags(items, vocabulary, tag_vectors, k=5)
    monkeypatch.setattr(tags, "_BLOCK", 7)
    assert tags.match_tags(items, vocabulary, tag_vectors, k=5) == whole


@pytest.mark.parametrize("items, vocabulary, k, match", [
    (np.zeros((1, 2)), ["a", "b"], 5, "all zeros"), (np.full((1, 2), np.nan), ["a", "b"], 5, "not finite"),
    (np.eye(2), ["a", "b"], 0, "k must be")])
def test_match_refusals(items, vocabulary, k, match):
    with pytest.raises(InputError, match=match):
        tags.match_tags(items, vocabulary, np.eye(2), k=k)


def test_match_of_float32_items_is_the_float64_one():
    rng = np.random.RandomState(1)
    vocabulary = [f"t{k:02d}" for k in range(30)]
    items, tag_vectors = rng.standard_normal((20, 6)).astype(np.float32), rng.standard_normal((30, 6))
    assert tags.match_tags(items, vocabulary, tag_vectors, k=4) == tags.match_tags(
        items.astype(np.float64), vocabulary, tag_vectors, k=4)


def test_load_embedder_names_the_extra(monkeypatch):
    def require(module, extra):
        raise MissingExtra(f"{module} is not installed: pip install 'textprefbench[{extra}]'")

    monkeypatch.setattr(tags, "require", require)
    with pytest.raises(MissingExtra, match=r"textprefbench\[tags\]"):
        tags.load_embedder()


# --- own item tags ---------------------------------------------------------------------------------------------


def embedder(**options) -> tags.Embedder:
    return tags.Embedder(FakeEmbedder(**options), "fake/embedder", "r1", "c" * 40)


def described(commit: str | None = "c" * 40) -> tags.Embedder:
    """The model-less Embedder of `embedder()` (what describe_embedder gives; commit None: not cached yet)."""
    return tags.Embedder(None, "fake/embedder", "r1", commit)


def test_vocabulary_is_sorted_and_checked():
    frame = pd.DataFrame({"tags": [["b", "a"], ["a", "c"], []]})
    assert tags.vocabulary(frame) == ["a", "b", "c"]
    with pytest.raises(InputError, match=r"the profiles of goodreads_x \(train\) have no tags"):
        tags.vocabulary(pd.DataFrame({"tags": [[]]}), where="goodreads_x (train)")


def test_tag_texts_follow_the_paper_per_source(linked_bench):
    for dataset in linked_bench.datasets:
        texts = tags.tag_texts(linked_bench, dataset)
        items = linked_bench.items(dataset).item_id.tolist()
        assert texts.index.tolist() == items
        full = linked_bench.item_text(dataset)
        if dataset.startswith("goodreads"):
            assert texts.tolist() == [full[item] for item in items]
        else:
            concise = linked_bench.item_metadata(dataset, ["text_concise"]).set_index("item_id").text_concise
            for item in items:
                reviews = render.split_item_text(full[item])[1][:3]
                assert texts[item] == render.concise_item_text(concise[item], reviews)
    assert any("Community User Reviews:" in text for text in tags.tag_texts(linked_bench, "amazon_x"))
    with pytest.raises(InputError, match="comes from a link output"):
        tags.tag_texts(data.Benchmark(linked_bench.root), "amazon_x")


def test_item_tag_table_embeds_blocks_in_item_order(linked_bench):
    model = embedder()
    tables = tags.item_tag_table(linked_bench, "amazon_x", model, batch_size=7, k=3)
    items = sorted(linked_bench.items("amazon_x").item_id)
    texts = tags.tag_texts(linked_bench, "amazon_x")
    calls = model.model.calls
    item_calls = [call for call in calls if call[1] is not None]
    assert [len(call[0]) for call in item_calls] == [7] * 11 + [3]  # blocks of batch_size items
    assert [text for call in item_calls for text in call[0]] == [texts[item] for item in items]
    assert {call[1] for call in item_calls} == {prompts.TAG_QUERY["amazon"]} and {call[2] for call in item_calls} == {
        tags.ENCODE_BATCH}
    tag_calls = [call for call in calls if call[1] is None]
    assert [call[2] for call in tag_calls] == [7, 7]  # one call per vocabulary, with batch_size
    for split, table in tables.items():
        words = tags.vocabulary(linked_bench.profiles("amazon_x", split))
        assert tag_calls[list(datasets.SPLITS).index(split)][0] == words
        assert table.item_id.tolist() == items and set(table.vocabulary) == {split}
        vectors = tags.embed(FakeEmbedder(), [texts[item] for item in items], prompt=prompts.TAG_QUERY["amazon"])
        assert table.tags.tolist() == tags.match_tags(vectors, words, tags.embed(FakeEmbedder(), words), k=3)


def test_derive_files_skip_and_refusals(linked_bench, tmp_path, capsys):
    own = ProfileSet(fakes.write_own_profiles(linked_bench, tmp_path / "profiles"))
    out = tmp_path / "tags"
    paths = tags.derive(linked_bench, "goodreads_x", out, embedder(), profiles=own, batch_size=9)
    assert paths == [out / "goodreads_x" / f"item_tags-{split}.parquet" for split in datasets.SPLITS]
    found = tags.TagSet(out)
    for split in datasets.SPLITS:
        provenance = found.provenance("goodreads_x", split)
        words = tags.vocabulary(own.table("goodreads_x", split))
        assert provenance["profiles"] == "own:" + own.digest("goodreads_x", split)
        assert provenance["writer_model"] == "fake/own-writer" and provenance["missing_profiles"] == 0
        assert provenance["vocabulary"]["size"] == len(words) and provenance["k"] == tags.K
        assert provenance["embedder_commit"] == "c" * 40 and provenance["item_text"]["item_metadata"] is None
        assert {tag for row in found.item_tags("goodreads_x", split) for tag in row} <= set(words)
        assert all(len(row) == tags.K for row in found.item_tags("goodreads_x", split))
    table = found.table("goodreads_x")
    assert list(table.columns) == ["item_id", "vocabulary", "tags"] and len(table) == 2 * 80
    assert table[["item_id", "vocabulary"]].equals(table[["item_id", "vocabulary"]].sort_values(
        ["item_id", "vocabulary"], ignore_index=True))
    assert not (out / "goodreads_x" / ".work").exists()  # removed once both vocabularies are written
    again = embedder()
    assert tags.derive(linked_bench, "goodreads_x", out, again, profiles=own, batch_size=9) == paths
    assert again.model.calls == [] and "already in" in capsys.readouterr().err
    with pytest.raises(InputError, match=r"\(k differ; .*\): use another --out"):
        tags.derive(linked_bench, "goodreads_x", out, embedder(), profiles=own, batch_size=9, k=2)
    with pytest.raises(InputError, match="profiles, vocabulary, writer_model differ"):
        tags.derive(linked_bench, "goodreads_x", out, embedder(), batch_size=9)  # the published profiles


def test_k_is_checked_before_embedding(linked_bench, tmp_path):
    for k in (0, True):
        for run in (lambda model: tags.item_tag_table(linked_bench, "goodreads_x", model, k=k),
                    lambda model: tags.derive(linked_bench, "goodreads_x", tmp_path / "out", model, k=k)):
            model = embedder()
            with pytest.raises(InputError, match="k must be"):
                run(model)
            assert model.model.calls == []


def test_derive_resumes_from_its_chunks(linked_bench, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tags, "CHUNK", 20)  # chunks of two blocks of 10 items
    out = tmp_path / "tags"
    with pytest.raises(RuntimeError, match="fail_after"):
        tags.derive(linked_bench, "amazon_x", out, embedder(fail_after=5), batch_size=10)
    work = out / "amazon_x" / ".work"
    assert len(list(work.glob("emb-*.npy"))) == 2  # chunks 0 and 1 (four blocks) were saved
    resumed = embedder()
    capsys.readouterr()
    tags.derive(linked_bench, "amazon_x", out, resumed, batch_size=10, splits=["train"])
    item_calls = [call for call in resumed.model.calls if call[1] is not None]
    assert len(item_calls) == 4  # the 40 items after the saved chunks
    total = len(tags.tag_texts(linked_bench, "amazon_x"))
    progress = [line.split(", ")[0] for line in capsys.readouterr().err.splitlines() if "item texts embedded" in line]
    assert progress == [f"amazon_x: {n} of {total} item texts embedded" for n in (60, total)]  # one per new chunk
    assert work.is_dir()  # kept for the test split
    whole = tags.item_tag_table(linked_bench, "amazon_x", embedder(), batch_size=10, splits=["train"])["train"]
    assert tags.TagSet(out).item_tags("amazon_x", "train").tolist() == whole.tags.tolist()
    other = embedder()
    tags.derive(linked_bench, "amazon_x", out, other, batch_size=10, splits=["test"])
    assert [call for call in other.model.calls if call[1] is not None] == [] and not work.exists()


def test_provenance_is_bound_to_its_table(linked_bench, tmp_path):
    own = ProfileSet(fakes.write_own_profiles(linked_bench, tmp_path / "profiles"))
    out, other = tmp_path / "tags", tmp_path / "other"
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=9)
    tags.derive(linked_bench, "amazon_x", other, embedder(), profiles=own, batch_size=9)
    path = tags.tags_path(out, "amazon_x", "test")
    path.write_bytes(tags.tags_path(other, "amazon_x", "test").read_bytes())  # the table of other profiles
    swapped = tags.TagSet(out)
    for read in (lambda: swapped.provenance("amazon_x", "test"), lambda: swapped.item_tags("amazon_x", "test"),
                 lambda: swapped.table("amazon_x"), lambda: swapped.digest("amazon_x", "test"),
                 lambda: linked_bench.item_tags("amazon_x", "test", own=swapped)):  # every reader checks it
        with pytest.raises(InputError, match="describes another table than item_tags-test.parquet"):
            read()
    path.unlink()  # as the message says
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=9)
    assert len(swapped.item_tags("amazon_x", "test")) == 80


def _added_column(table, path):
    pq.write_table(table.append_column("created", pa.array([pd.Timestamp("2026-01-01")] * table.num_rows)), path)


def _string_view(table, path):
    """Text columns as string_view, as pandas 3 or Polars may write them."""
    try:
        pq.write_table(table.cast(pa.schema([field.with_type(
            pa.list_(pa.string_view()) if field.name == "tags" else pa.string_view()
            if datasets.is_string_type(field.type) else field.type) for field in table.schema])), path)
    except (AttributeError, pa.ArrowNotImplementedError) as error:
        pytest.skip(f"pyarrow {pa.__version__} cannot write string_view to Parquet ({error})")


@pytest.mark.parametrize("folder, rewrite", [("k=5", _added_column), ("model=small", _added_column),
                                             ("tags", _string_view)])
def test_a_rewritten_table_reads_the_same_tags_with_the_same_digest(linked_bench, tmp_path, folder, rewrite):
    """Hive-like folder names, extra columns or string_view columns change neither the tags nor the digest."""
    out = tmp_path / folder
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=9)
    found = tags.TagSet(out)
    expected, digest = found.item_tags("amazon_x", "test"), found.digest("amazon_x", "test")
    assert list(found.table("amazon_x").columns) == list(tags.COLUMNS)
    path = tags.tags_path(out, "amazon_x", "test")
    rewrite(pq.read_table(path, partitioning=None), path)
    again = tags.TagSet(out)
    assert again.digest("amazon_x", "test") == digest and again.item_tags("amazon_x", "test").equals(expected)
    assert tags.pending(linked_bench, "amazon_x", out, described(), batch_size=9) == []


def test_pending_checks_before_the_load_and_redoes_a_stopped_write(linked_bench, tmp_path, capsys):
    out = tmp_path / "tags"
    known = described()
    assert tags.pending(linked_bench, "amazon_x", out, known, batch_size=9) == list(datasets.SPLITS)
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=9)
    assert tags.pending(linked_bench, "amazon_x", out, known, batch_size=9) == []
    with pytest.raises(InputError, match=r"\(k differ; .*\): use another --out"):
        tags.pending(linked_bench, "amazon_x", out, known, batch_size=9, k=2)
    uncached = described(None)  # a commit not known before the load is not compared
    assert tags.pending(linked_bench, "amazon_x", out, uncached, batch_size=9) == []
    with pytest.raises(InputError, match="batch_size differ"):
        tags.pending(linked_bench, "amazon_x", out, uncached, batch_size=8)
    # The Parquet written, the .json not (a job stopped between the two writes): made again in the same folder.
    path = tags.tags_path(out, "amazon_x", "test")
    path.with_suffix(".json").unlink()
    assert tags.pending(linked_bench, "amazon_x", out, known, batch_size=9) == ["test"]
    capsys.readouterr()
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=9)
    assert "matching the tags of test" in capsys.readouterr().err
    assert tags.TagSet(out).provenance("amazon_x", "test")["batch_size"] == 9
    path.with_suffix(".json").write_text("{")  # a .json cut short
    assert tags.pending(linked_bench, "amazon_x", out, known, batch_size=9) == ["test"]


def test_both_vocabularies_of_a_folder_share_their_settings(linked_bench, tmp_path):
    """A model is selected on train and tested on test: both splits of a folder need one setting."""
    out = tmp_path / "tags"
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=9, splits=["test"])
    for call in (tags.derive, tags.pending):
        model = embedder() if call is tags.derive else described()
        with pytest.raises(InputError, match=r"item_tags-test.parquet holds item tags of other .*\(k differ;"):
            call(linked_bench, "amazon_x", out, model, batch_size=9, splits=["train"], k=2)
        with pytest.raises(InputError, match=r"embedder, embedder_commit, embedder_revision differ"):
            call(linked_bench, "amazon_x", out, tags.Embedder(model.model, "other/embedder", "r2", "d" * 40),
                 batch_size=9, splits=["train"])
    assert tags.pending(linked_bench, "amazon_x", out, described(None), batch_size=9,
                        splits=["train"]) == ["train"]  # the commit is checked once known


def test_split_vocabulary_names_the_dataset_and_split(linked_bench, tmp_path):
    root = fakes.write_own_profiles(linked_bench, tmp_path / "profiles")
    path = root / "amazon_x" / "profiles-train.parquet"
    table = pq.read_table(path)
    pq.write_table(table.set_column(table.column_names.index("tags"), "tags",
                                    pa.array([[]] * table.num_rows, table.schema.field("tags").type)), path)
    with pytest.raises(InputError, match=r"the profiles of amazon_x \(train\) have no tags"):
        tags.split_vocabulary(linked_bench, "amazon_x", "train", ProfileSet(root))


def test_derive_needs_complete_own_profiles(linked_bench, tmp_path):
    own = ProfileSet(fakes.write_own_profiles(linked_bench, tmp_path / "profiles", drop=2))
    with pytest.raises(InputError, match=r"own profiles cover 10 of 12 users of amazon_x \(test\): profile "
                                         "them again with `textprefbench profile --split test` and more "
                                         "--attempts .* into a new --out"):
        tags.derive(linked_bench, "amazon_x", tmp_path / "tags", embedder(), profiles=own)
    assert not (tmp_path / "tags").exists()  # a refused derive leaves no folder
    tags.derive(linked_bench, "amazon_x", tmp_path / "tags", embedder(), profiles=own, allow_missing=True)
    assert tags.TagSet(tmp_path / "tags").provenance("amazon_x", "test")["missing_profiles"] == 2


def test_tag_set_checks_its_files(linked_bench, tmp_path):
    tags.derive(linked_bench, "amazon_x", tmp_path / "tags", embedder(), splits=["test"])
    found = tags.TagSet(tmp_path / "tags")
    with pytest.raises(InputError, match="--linked DIR --profiles DIR --dataset amazon_x --split train .*with the "
                                         "--profiles of the other item tags"):
        found.item_tags("amazon_x", "train")
    path = tags.tags_path(tmp_path / "tags", "amazon_x", "test")
    table = pq.read_table(path)
    for change, match in ((lambda t: t.slice(0, 3).append_column("x", pa.array([1, 2, 3])).drop_columns("tags"),
                           "lacks the column tags"),
                          (lambda t: pa.concat_tables([t, t.slice(0, 1)]), "its own item_id"),
                          (lambda t: t.set_column(1, "vocabulary", pa.array(["train"] * t.num_rows)),
                           "vocabulary test"),
                          (lambda t: t.set_column(2, "tags", pa.array(["x"] * t.num_rows)), "lists of text")):
        pq.write_table(change(table), path)
        with pytest.raises(InputError, match=match):
            tags.TagSet(tmp_path / "tags").item_tags("amazon_x", "test")
    pq.write_table(table.slice(1), path)  # an item missing: the catalogue check of Benchmark.item_tags
    meta = path.with_suffix(".json")
    meta.write_text(json.dumps(json.loads(meta.read_text()) | {"table": identity.table_digest(table.slice(1))}))
    with pytest.raises(InputError, match="do not tag every item of the items table"):
        linked_bench.item_tags("amazon_x", "test", own=tags.TagSet(tmp_path / "tags"))
    with pytest.raises(InputError, match="not a folder"):
        tags.TagSet(tmp_path / "nowhere")


def test_the_default_revision_follows_the_model(tmp_path):
    """Without a revision: EMBEDDER's pinned one, the latest for another model, none for a local folder."""
    assert tags.describe_embedder().revision == tags.EMBEDDER_REVISION
    assert tags.describe_embedder("org/other").revision is None
    assert tags.describe_embedder(str(tmp_path)).revision is None
    assert tags.describe_embedder(revision="main").revision == "main"


def test_open_embedder_records_the_snapshot_commit(monkeypatch, tmp_path):
    monkeypatch.setattr(tags, "load_embedder", lambda *args, **kwargs: FakeEmbedder())
    snapshot = tmp_path / "models--x--y" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda name, file, revision=None: str(snapshot / file))
    found = tags.open_embedder("x/y", revision="main")
    expected = ("x/y", "main", "a" * 40, "cpu", "float32")
    assert (found.name, found.revision, found.commit, found.device, found.dtype) == expected
    local = tags.open_embedder(str(snapshot), revision=None)
    assert local.commit is None and local.revision is None
    with pytest.raises(InputError, match="is a folder"):
        tags.open_embedder(str(snapshot), revision="main")
    assert json.loads(json.dumps({"device": found.device}))  # plain text


@pytest.mark.skipif(not os.environ.get("TEXTPREFBENCH_EMBEDDER"),
                    reason="set TEXTPREFBENCH_EMBEDDER to a small sentence-transformers model (downloaded once)")
def test_the_real_library_loads_embeds_and_tags():
    """The calls into sentence-transformers, on a small CPU model: CI runs this at the extra's lower bound."""
    pytest.importorskip("sentence_transformers")
    name = os.environ["TEXTPREFBENCH_EMBEDDER"]
    embedder = tags.open_embedder(name, revision="main", device="cpu")  # load_embedder, and the snapshot commit
    model = embedder.model
    assert embedder.device == "cpu" and embedder.dtype.endswith("float32") and len(embedder.commit or "") == 40
    vectors = tags.embed(model, ["a dark tale", "a big war"], prompt=prompts.TAG_QUERY["goodreads"], batch_size=1)
    assert vectors.dtype == np.float32 and vectors.shape[0] == 2
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-5)
    assert not np.allclose(vectors, tags.embed(model, ["a dark tale", "a big war"]))  # the prompt is used
    vocabulary = ["cosy", "dark", "war"]
    found = tags.match_tags(tags.embed(model, ["A grim tale", "A big war"], prompt=prompts.TAG_QUERY["goodreads"]),
                            vocabulary, tags.embed(model, vocabulary), k=2)
    assert len(found) == 2 and all(len(row) == 2 and set(row) <= set(vocabulary) for row in found)
