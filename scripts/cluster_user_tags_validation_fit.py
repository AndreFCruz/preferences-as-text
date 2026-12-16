#!/usr/bin/env python3
"""Cluster user tags by fitting on validation and assigning both validation and test.

This script:
- Loads validation and test serialized user profiles
- Extracts unique tags for each split
- Encodes tags with a sentence-transformers model
- Fits SpectralClustering on validation tag similarities
- Computes cluster centroids from validation embeddings
- Assigns clusters to validation and test tags (validation via fitted labels, test via nearest centroid)
- Saves per-split artifacts under ``<parent>/<profiles_stem>/...``
- Saves merged artifacts (combined user_to_tags and tags_to_cluster) under
  a ``merged_val_test_*`` directory for use by supervised tabular test configs
  that train on both validation and test users

Supports GoodReads and Amazon datasets via the ``--dataset`` argument.
"""
from __future__ import annotations

import json
import logging
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
from joblib import dump
from sklearn.cluster import SpectralClustering

from llms_for_md.utils import setup_log_file
from llms_for_md.llm_utils import (
    resolve_model_name_or_path,
    load_sentence_transformer_model,
)

from utils.commons import maybe_copy_cache_dir_to_tmp, sanitize_name

from llms_for_md.amazon_data.prompts import PRODUCT_TAGS_QUERY_PROMPT


# Dataset-specific configurations
DATASET_CONFIG: dict[str, dict[str, Any]] = {
    "goodreads": {
        "prompt": (
            "Instruct: Given self-reported reading preferences, retrieve relevant "
            "fine-grained book tags that match the user's reading preferences.\n"
            "Reading preference:"
        ),
        "results_subdir": "goodreads",
        "log_filename": "cluster_goodreads_user_tags.log",
    },
    "amazon": {
        "prompt": PRODUCT_TAGS_QUERY_PROMPT,
        "results_subdir": "amazon",
        "log_filename": "cluster_amazon_user_tags.log",
    },
}

DatasetName = Literal["goodreads", "amazon"]


def _load_user_to_tags(user_profiles_path: Path) -> dict[str, list[str]]:
    with open(user_profiles_path, "r") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} user profiles from {user_profiles_path.as_posix()}...")
    return {dct["user_id"]: dct.get("tags", []) for dct in data.values()}


def _unique_tags(user_to_tags: dict[str, list[str]]) -> list[str]:
    tags: set[str] = set()
    for tag_list in user_to_tags.values():
        tags.update(tag_list)
    return list(tags)


def _encode_tags(
    *,
    tags: list[str],
    model,
    prompt: str | None,
    batch_size: int,
    show_progress: bool,
    normalize_embeddings: bool = True,
) -> np.ndarray:
    return model.encode(
        tags,
        prompt=prompt,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
    )


def _extract_hash(path: Path) -> str | None:
    """Extract the 8-char hex hash from a profile filename like ..._{hash}.json."""
    import re
    m = re.search(r"_([a-f0-9]{8})\.json$", path.name)
    return m.group(1) if m else None


def _merged_output_dir(val_path: Path, test_path: Path) -> Path:
    """Derive a merged output directory from validation and test profile paths.

    Naming convention:
    - Same hash:        ``...{dataset}_merged_val_test_{hash}``
    - Different hashes: ``...{dataset}_merged_val_{val_hash}_test_{test_hash}``

    The merged dir sits next to the per-split dirs (same parent).
    """
    import re as _re

    val_hash = _extract_hash(val_path)
    test_hash = _extract_hash(test_path)
    if val_hash is None or test_hash is None:
        raise ValueError(
            f"Could not extract hash from profile paths: {val_path.name}, {test_path.name}"
        )

    # Profile stems follow: user_profiles_{dataset}_{provider}_{model}_{split}_{hash}
    # Extract the dataset prefix by splitting before the provider/model part.
    # Known provider prefixes in sanitized form: azure_, openai_, bifrost_
    stem = val_path.stem
    m = _re.search(r"^(user_profiles_.+?)_(azure_|openai_|bifrost_)", stem)
    if m:
        dataset_prefix = m.group(1)
    else:
        # Fallback: strip everything from _validation_ onward
        dataset_prefix = stem.rsplit("_validation_", 1)[0]

    if val_hash == test_hash:
        merged_name = f"{dataset_prefix}_merged_val_test_{val_hash}"
    else:
        merged_name = f"{dataset_prefix}_merged_val_{val_hash}_test_{test_hash}"

    return val_path.parent / merged_name


def _save_artifacts(
    *,
    out_dir: Path,
    model_name_or_path: str,
    n_clusters: int,
    tag_to_cluster: dict[str, int],
    cluster_to_tags: dict[int, list[str]],
    user_to_tags: dict[str, list[str]],
    spectral: SpectralClustering | None = None,
    centroids: np.ndarray | None = None,
    file_suffix: str = "",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving artifacts under {out_dir.as_posix()}...")

    sanitized_model_name = sanitize_name(model_name_or_path)

    cluster_to_tags_path = out_dir / f"cluster_to_tags.{sanitized_model_name}.{n_clusters}{file_suffix}.json"
    tag_to_cluster_path = out_dir / f"tags_to_cluster.{sanitized_model_name}.{n_clusters}{file_suffix}.json"
    user_to_tags_path = out_dir / "user_to_tags.json"

    with open(cluster_to_tags_path, "w") as f:
        json.dump({int(k): v for k, v in cluster_to_tags.items()}, f, indent=2)
    with open(tag_to_cluster_path, "w") as f:
        json.dump(tag_to_cluster, f, indent=2)
    with open(user_to_tags_path, "w") as f:
        json.dump(user_to_tags, f, indent=2)

    if spectral is not None:
        spectral_model_path = out_dir / f"spectral_clustering.{sanitized_model_name}.{n_clusters}{file_suffix}.joblib"
        dump(spectral, spectral_model_path, compress=3)
    if centroids is not None:
        centroids_path = out_dir / f"cluster_centroids.{sanitized_model_name}.{n_clusters}{file_suffix}.npy"
        np.save(centroids_path, centroids)


def cluster_validation_and_test_tags(
    *,
    validation_user_profiles_path: Path,
    test_user_profiles_path: Path,
    model_name_or_path: str,
    n_clusters: int,
    dataset: DatasetName = "goodreads",
    batch_size: int = 100,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Fit on validation tags and assign clusters to both validation and test.

    Parameters
    ----------
    validation_user_profiles_path : Path
        Path to serialized validation user profiles JSON file.
    test_user_profiles_path : Path
        Path to serialized test user profiles JSON file.
    model_name_or_path : str
        Sentence-transformers model to use for embeddings.
    n_clusters : int
        Number of clusters for SpectralClustering.
    dataset : {"goodreads", "amazon"}, optional
        Dataset name to use for prompt selection, by default "goodreads".
    batch_size : int, optional
        Batch size for embeddings, by default 100.
    cache_dir : Path | None, optional
        Cache directory for local models, by default None.

    Returns
    -------
    dict[str, Any]
        Summary dictionary with small metadata for both splits.
    """
    config = DATASET_CONFIG[dataset]
    prompt = config["prompt"]

    # Load model
    logging.info("Resolving sentence-transformers model with name or path '%s' ...", model_name_or_path)
    resolved_model = resolve_model_name_or_path(model_name_or_path)
    logging.info("Loading model with name or path '%s' ...", resolved_model)
    model = load_sentence_transformer_model(resolved_model, cache_dir=cache_dir)
    logging.info("Loaded sentence-transformers model with name or path '%s' successfully.", resolved_model)

    # Load profiles -> user_to_tags
    val_user_to_tags = _load_user_to_tags(validation_user_profiles_path)
    test_user_to_tags = _load_user_to_tags(test_user_profiles_path)

    # Unique tags per-split
    val_tags = _unique_tags(val_user_to_tags)
    test_tags = _unique_tags(test_user_to_tags)

    # Encode
    logging.info(f"Encoding {len(val_tags)} validation tags...")
    val_emb = _encode_tags(
        tags=val_tags,
        model=model,
        prompt=prompt,
        batch_size=batch_size,
        show_progress=True,
    )
    logging.info(f"Encoding {len(test_tags)} test tags...")
    test_emb = _encode_tags(
        tags=test_tags,
        model=model,
        prompt=prompt,
        batch_size=batch_size,
        show_progress=True,
    )

    # Similarity matrix on validation
    logging.info("Building validation similarity matrix and fitting SpectralClustering...")
    val_sim = model.similarity(val_emb, val_emb)

    spectral = SpectralClustering(
        n_clusters=n_clusters,
        affinity="precomputed",
        random_state=42,
        assign_labels="kmeans",
    )
    val_labels = spectral.fit_predict(val_sim)

    # Validation mappings
    val_tag_to_cluster = {tag: int(lbl) for tag, lbl in zip(val_tags, val_labels)}
    val_cluster_to_tags: dict[int, list[str]] = defaultdict(list)
    for t, c in val_tag_to_cluster.items():
        val_cluster_to_tags[c].append(t)

    # Compute centroids in embedding space
    d = val_emb.shape[1]
    centroids = np.zeros((n_clusters, d), dtype=val_emb.dtype)
    for c in range(n_clusters):
        idx = np.where(val_labels == c)[0]
        if len(idx) > 0:
            vec = val_emb[idx].mean(axis=0)
            norm = np.linalg.norm(vec)
            centroids[c] = vec / (norm + 1e-12)
        else:
            centroids[c] = np.zeros(d, dtype=val_emb.dtype)

    # Assign test via nearest centroid (cosine similarity via dot-product as embeddings are normalized)
    logging.info("Assigning clusters to test tags via nearest centroid...")
    test_sims = test_emb @ centroids.T
    test_labels = np.argmax(test_sims, axis=1)

    test_tag_to_cluster = {tag: int(lbl) for tag, lbl in zip(test_tags, test_labels)}
    test_cluster_to_tags: dict[int, list[str]] = defaultdict(list)
    for t, c in test_tag_to_cluster.items():
        test_cluster_to_tags[c].append(t)

    # Save artifacts under profiles stem folders
    val_out_dir = validation_user_profiles_path.parent / validation_user_profiles_path.stem
    test_out_dir = test_user_profiles_path.parent / test_user_profiles_path.stem

    _save_artifacts(
        out_dir=val_out_dir,
        model_name_or_path=model_name_or_path,
        n_clusters=n_clusters,
        tag_to_cluster=val_tag_to_cluster,
        cluster_to_tags=val_cluster_to_tags,
        user_to_tags=val_user_to_tags,
        spectral=spectral,
        centroids=centroids,
    )
    _save_artifacts(
        out_dir=test_out_dir,
        model_name_or_path=model_name_or_path,
        n_clusters=n_clusters,
        tag_to_cluster=test_tag_to_cluster,
        cluster_to_tags=test_cluster_to_tags,
        user_to_tags=test_user_to_tags,
        file_suffix=".fit-on-validation",
    )

    # Merged validation+test: combined user_to_tags and tags_to_cluster.
    # All tags map to the same K clusters (fit on validation). Validation
    # assignments take precedence for the small number of tags that appear
    # in both splits (spectral-fit labels are more accurate than
    # nearest-centroid assignments).
    merged_tag_to_cluster = {**test_tag_to_cluster, **val_tag_to_cluster}
    merged_cluster_to_tags: dict[int, list[str]] = defaultdict(list)
    for t, c in merged_tag_to_cluster.items():
        merged_cluster_to_tags[c].append(t)
    merged_user_to_tags = {**test_user_to_tags, **val_user_to_tags}

    merged_out_dir = _merged_output_dir(
        validation_user_profiles_path, test_user_profiles_path
    )
    _save_artifacts(
        out_dir=merged_out_dir,
        model_name_or_path=model_name_or_path,
        n_clusters=n_clusters,
        tag_to_cluster=merged_tag_to_cluster,
        cluster_to_tags=merged_cluster_to_tags,
        user_to_tags=merged_user_to_tags,
        file_suffix=".merged-val-test",
    )

    return {
        "validation": {
            "num_tags": len(val_tags),
            "num_clusters": n_clusters,
            "out_dir": val_out_dir.as_posix(),
        },
        "test": {
            "num_tags": len(test_tags),
            "out_dir": test_out_dir.as_posix(),
        },
        "merged": {
            "num_tags": len(merged_tag_to_cluster),
            "num_users": len(merged_user_to_tags),
            "out_dir": merged_out_dir.as_posix(),
        },
        "model": model_name_or_path,
    }


def build_arg_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Cluster user tags: fit on validation, assign validation and test")
    parser.add_argument(
        "--validation-user-profiles-path",
        type=Path,
        required=True,
        help="Path to serialized validation user profiles JSON file",
    )
    parser.add_argument(
        "--test-user-profiles-path",
        type=Path,
        required=True,
        help="Path to serialized test user profiles JSON file",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Sentence-transformers model name or local path",
    )
    parser.add_argument(
        "--n-clusters",
        type=int,
        required=True,
        help="Number of clusters for SpectralClustering",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=list(DATASET_CONFIG.keys()),
        default="goodreads",
        help="Dataset to use (controls prompt and default paths). Choices: %(choices)s (default: %(default)s)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Batch size for embedding tags (default: 100)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory to save log file (default: results/<dataset>)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory to cache local models in (default: None)",
    )
    parser.add_argument(
        "--use-tmp-dir",
        action="store_true",
        help="Copy models cache-dir to /tmp before using them (default: False)",
        required=False,
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level",
    )
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    # Get dataset-specific configuration
    config = DATASET_CONFIG[args.dataset]

    # Set-up logging to file
    if args.results_dir is not None:
        results_dir = Path(args.results_dir)
    else:
        results_dir = Path(__file__).parent.parent / "results" / config["results_subdir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    log_file = results_dir / config["log_filename"]
    setup_log_file(
        logger_name=None,
        file_path=log_file,
        console_level=getattr(logging, args.log_level),
        file_level=logging.DEBUG,
    )

    cache_dir = args.cache_dir
    if cache_dir is not None:
        cache_dir = maybe_copy_cache_dir_to_tmp(cache_dir, use_tmp_dir=args.use_tmp_dir)

    summary = cluster_validation_and_test_tags(
        validation_user_profiles_path=args.validation_user_profiles_path,
        test_user_profiles_path=args.test_user_profiles_path,
        model_name_or_path=args.model_name,
        n_clusters=args.n_clusters,
        dataset=args.dataset,
        batch_size=args.batch_size,
        cache_dir=cache_dir,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
