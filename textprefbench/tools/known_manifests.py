"""Rebuild src/textprefbench/resources/known_manifests.json from the commits of the benchmark on the Hugging Face Hub.

It lists, for each MANIFEST.json the Hub ever served (by SHA-256), the commits that hold it, oldest first, so that a
plain copy of the benchmark is recognised; and once, since it is the same in all of them, the SHA-256 of the files that
fix a run's inputs, so that runs of prefs-bench 0.1-0.3, which recorded only the SHA-256 of their MANIFEST.json, keep
evaluating. The one copy without commits, that of the leaderboard's open-weight runs, is kept.
Refresh the file at each release, together with hub.TESTED_REVISION:

    python textprefbench/tools/known_manifests.py

Downloads one MANIFEST.json per commit (about 50 KB each) into the Hugging Face cache.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from textprefbench import hub

RESOURCE = Path(__file__).resolve().parents[1] / "src/textprefbench/resources/known_manifests.json"


def hub_commits() -> list[tuple[str, bytes]]:
    """(commit, MANIFEST.json bytes) of every Hub commit that has one, oldest first."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    commits = []
    for commit in reversed(HfApi().list_repo_commits(hub.REPO_ID, repo_type="dataset")):
        try:
            path = hf_hub_download(hub.REPO_ID, "MANIFEST.json", repo_type="dataset", revision=commit.commit_id)
        except EntryNotFoundError:
            continue
        commits.append((commit.commit_id, Path(path).read_bytes()))
    return commits


def build(commits: list[tuple[str, bytes]], saved: dict) -> dict:
    """The resource from `commits` (as `hub_commits`) and the `saved` one, whose run files every commit must have."""
    manifests: dict[str, list[str]] = {sha256: [] for sha256, held in saved["manifests"].items() if not held}
    for commit, data in commits:
        listed = json.loads(data)["files"]
        if changed := [rel for rel, sha256 in saved["files"].items() if listed.get(rel, {}).get("sha256") != sha256]:
            raise SystemExit(f"commit {commit} changes {changed[0]}, which known_manifests.json holds once for all "
                             "commits")
        manifests.setdefault(hashlib.sha256(data).hexdigest(), []).append(commit)
    if not any(hub.TESTED_REVISION in held for held in manifests.values()):
        raise SystemExit(f"hub.TESTED_REVISION {hub.TESTED_REVISION} is not a commit of {hub.REPO_ID} with a "
                         "MANIFEST.json")
    return {"repo": hub.REPO_ID, "files": saved["files"], "manifests": manifests}


if __name__ == "__main__":
    resource = build(hub_commits(), json.loads(RESOURCE.read_text(encoding="utf-8")))
    RESOURCE.write_text(json.dumps(resource, indent=1) + "\n", encoding="utf-8")
    print(f"{RESOURCE}: {len(resource['manifests'])} manifests")
