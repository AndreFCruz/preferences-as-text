# Development

From the root of a clone:

```bash
python -m pip install -e "./textprefbench[all]" -e ./paper -r paper/requirements/tests.txt
(cd textprefbench && python -m pytest && flake8 src tests tools)      # the package
python -m pytest paper/tests                                          # the code of the paper's experiments
```

Run the two test suites as separate calls: they share test file names. Without `./paper`, install `flake8` and
`flake8-pyproject` for the package's lint.

## Tests

The package's tests (`textprefbench/tests/`) run on synthetic downloads made by `tests/fakes.py` and on
`textprefbench.testing.FakeAPIClient`, and need no network, GPU or benchmark download. Tests that need more carry a
marker and are skipped when it is missing:

| Marker | Needs |
|---|---|
| `benchmark` | every part of a download (`--include all`): `TEXTPREFBENCH_DATA`, or the Hugging Face cache at the tested revision |
| `gpu` | `TEXTPREFBENCH_GPU=1`, a GPU and vLLM |
| `private` | `TEXTPREFBENCH_V2`: the authors' private copy of the full benchmark (prints digests and counts only) |

`TEXTPREFBENCH_REQUIRE=benchmark` turns those skips into failures, as in CI.

CI (`.github/workflows/tests.yml`) runs:

| Job | Checks |
|---|---|
| `lint` | flake8 on the package, the paper's code and the rest |
| `package` | the package's suite on the core install, then with `[all]` |
| `package-lowest`, `package-latest` | the suite on the lowest versions `pyproject.toml` allows (raise a bound when it fails) and on the newest |
| `package-tags` | the item-tag tests with a small real embedder on the CPU |
| `paper` | the paper's suite |
| `benchmark-data` | the tests marked `benchmark` |
| `build` | the sdist and the wheel, installed and tested |
| `docs` | a strict build of this site |

## Documentation

This site is MkDocs with the Material theme: `mkdocs.yml` and the pages in `docs/`. `docs/hooks.py` generates the
[command-line reference](cli.md) from the parsers. A push to `main` publishes it with the project website
(`.github/workflows/pages.yml`).

```bash
python -m pip install -r docs/requirements.txt
mkdocs serve                  # preview
mkdocs build --strict         # a broken link or anchor fails; writes build/docs/
```

What differs from the paper belongs in `docs/paper/`; a test keeps it out of the guides.

## Maintainer tools

The scripts in `textprefbench/tools/` are not installed with the package:

| Script | Does | Run it when |
|---|---|---|
| `known_manifests.py` | rebuilds `resources/known_manifests.json`, the versions of the benchmark's `MANIFEST.json`, so that runs made on older revisions evaluate | the benchmark on the Hub changes |
| `make_link_reference.py` | rebuilds `resources/link_reference.json`, the row counts and digests that `link` checks against, from the authors' private copy (`--v2`) and `link reviews` outputs (`--reviews`), in the pinned environment | the benchmark's linked tables change |

## Release

1. Set `hub.TESTED_REVISION` to the benchmark commit the release was tested with, and refresh both resources with the
   tools above.
2. Bump `textprefbench/src/textprefbench/_version.py` and add the changes to `textprefbench/CHANGELOG.md`.
3. Tag the commit on `main` as `textprefbench-v<version>` and push the tag. The publish workflow tests and builds
   the package. Review the run and approve the `pypi` deployment to upload the distributions through trusted publishing.

Resource and model settings files ship in the wheel through `[tool.setuptools.package-data]` in
`textprefbench/pyproject.toml`; the `build` job checks its content. The sdist holds no tests: they need the
repository.
