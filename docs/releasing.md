# Releasing Volokitin Vision

The [PyPI workflow](../.github/workflows/publish.yml) runs only on manual
dispatch. A branch push, a tag or a GitHub Release cannot publish the package.
GitHub Actions rebuilds from the approved revision. Only the final job has
OIDC permission. It downloads the validated artifact by ID and publishes with
attestations. No PyPI password or long-lived API token is needed.

## Before the first upload

1. Confirm the [GitHub environment](https://github.com/yvolokitin/volokitin-vision/settings/environments)
   is named `pypi`, permits the branch `main` only and has a required reviewer.
   For a single maintainer, the owner must be able to approve their own run.
2. Sign in to the intended owner account on PyPI and enable two-factor
   authentication. Use [Publishing](https://pypi.org/manage/account/publishing/)
   to add a **pending GitHub publisher** with the following fields.

| PyPI field | Value |
| --- | --- |
| PyPI project name | `volokitin-vision` |
| Owner | `yvolokitin` |
| Repository name | `volokitin-vision` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

The [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
does not reserve the name. Check [PyPI JSON](https://pypi.org/pypi/volokitin-vision/json)
and the [Simple Index](https://pypi.org/simple/volokitin-vision/) again before
the first upload. If the project exists, verify ownership before continuing.
Subsequent releases use the publisher associated with the existing project.

## Local review

Keep the canonical version in `pyproject.toml`. Update the README pins,
[CHANGELOG](../CHANGELOG.md) and versioned notes together. Keep the public
import, CLI and plugin entry point group consistent. New in-tree detectors
need a reviewed entry in [the archive check](../tools/check_dist.py).
Keep heavy dependencies optional and imports lazy. Add compatibility tests
for old checkpoints when changing a backend or bumping a format version.
See the [adapter contracts](adapters.md).

From the repository root, use a fresh output directory and Python 3.12.

```bash
set -eu
project="$PWD"
work="$(mktemp -d)"
python3.12 -m venv "$work/build"
"$work/build/bin/python" -m pip install -r requirements-build.txt check-wheel-contents
SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)" "$work/build/bin/python" -m build -o "$work/dist"
"$work/build/bin/python" -m twine check --strict "$work"/dist/*
"$work/build/bin/check-wheel-contents" "$work"/dist/*.whl
"$work/build/bin/python" tools/check_dist.py "$work/dist"
python3.12 -m venv "$work/runtime"
(
  cd "$work"
  source runtime/bin/activate
  python -m pip install dist/*.whl
  python -m pip check
  volokitin-vision doctor
  python -m volokitin_vision --version
  python -I "$project/tools/test_wheel.py"
)
```

For the integration pass, install the same wheel with extras in that runtime.
Set `VV_WEIGHTS` to an absolute path to the official Small weights, `VV_DATASET`
to a small COCO train/valid dataset, and `VV_FLOORBALL` to the directory
containing the UVG-VCM v1.1 `frame1.png` and `FloorballGame_annotations.json`.
Keep all three outside the checkout. The [data notes](../DATASETS.md) describe
the sources. When a fixture is absent, its corresponding test is skipped if
the opt-in variable is unset.

```bash
(
  cd "$work"
  source runtime/bin/activate
  wheel=$(echo dist/*.whl)
  python -m pip install "$wheel[train,detail,legacy]"
  python -m pip check
  VV_INTEGRATION=1 VV_DEVICE=cpu HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 \
    python -I "$project/tools/test_wheel.py"
)
```

## After explicit release approval

1. Merge the reviewed changes into `main` and wait for the CPU workflow on
   that exact commit to pass. Confirm the README and changelog links resolve.
2. Create and push a new annotated tag `v0.4.0a1` on that commit. For later
   releases use `v` followed by the exact project version. Never move a released tag.
3. In [Publish to PyPI](https://github.com/yvolokitin/volokitin-vision/actions/workflows/publish.yml)
   select **Run workflow**, branch `main`, version `0.4.0a1` without `v`.
   The CLI equivalent is `gh workflow run publish.yml --ref main -f version=0.4.0a1`.
   The workflow requires the tag and the selected main revision to match.
4. Review the build summary, artifact and checksums for that revision.
   The commit timestamp and build tools can change digests across builds.
   Approving the pending `pypi` deployment authorizes the public upload.
5. Check the [project files](https://pypi.org/project/volokitin-vision/0.4.0a1/#files),
   SHA-256 values and attestations. In a new environment install
   `volokitin-vision[rfdetr]==0.4.0a1` from PyPI, run `doctor`, `classes`
   and a real prediction. Use the [notes](releases/0.4.0a1.md) for a GitHub
   prerelease on the same tag.

After an interrupted upload, inspect the files already on PyPI before retrying.
PyPI disallows reuse of a published filename. If the content needs correction,
publish a new version, such as `0.4.0a2`.
