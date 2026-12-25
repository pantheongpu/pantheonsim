# Release checklist: PyPI and conda-forge

What the project owner does, in order, to put PantheonSim on PyPI and conda-forge. Everything the repository can do by itself is
already done and tested in CI ([packaging.md](../packaging.md) explains how); this page lists only the steps that need an account.
Checked 2026-12-11: `pantheonsim`, `pantheonsim-cu12` and `pantheon-sim` answer 404 on both pypi.org and test.pypi.org (free), there
is no `pantheonsim-feedstock` on conda-forge, and the tag `v0.2.2` already contains `pyproject.toml` and the packaging, so it can be
the first published version.

## 1. GitHub (repository settings, once)

1. Settings, Environments, New environment: `testpypi` (no rules) and `pypi` (add yourself as a required reviewer, so a publish waits for you).

## 2. PyPI and TestPyPI (once, per site)

Do this at https://test.pypi.org first, then at https://pypi.org (separate accounts, separate settings).

1. Account settings, Publishing, "Add a new pending publisher". Fill in, once for each project name:

   | Field | `pantheonsim` | `pantheonsim-cu12` |
   |---|---|---|
   | PyPI project name | `pantheonsim` | `pantheonsim-cu12` |
   | Owner | `pantheongpu` | `pantheongpu` |
   | Repository name | `pantheonsim` | `pantheonsim` |
   | Workflow name | `publish-pypi.yml` | `publish-pypi.yml` |
   | Environment name | `testpypi` on test.pypi.org, `pypi` on pypi.org | the same |

2. A pending publisher does not hold the name: the first upload creates the project. Nothing else is needed.
3. Turn on two-factor authentication for the account if it is not on (PyPI requires it).

## 3. Dry run (uploads nothing)

Actions, "Publish to PyPI", Run workflow: `tag` = `v0.2.2`, `repository` = `testpypi`, `publish` = **off**. It checks that the tag is the
version in `CMakeLists.txt`, builds both wheels, checks them with auditwheel, installs each in clean containers and runs the simulator.
The same jobs run on every pull request that touches packaging, and a hand run on `main` is the first check to make.

## 4. First upload

1. Same workflow, `repository` = `testpypi`, `publish` = **on**. Approve the environment if asked.
2. In a clean environment (no GPU needed):

   ```bash
   python3 -m venv /tmp/t && /tmp/t/bin/pip install -i https://test.pypi.org/simple/ pantheonsim
   /tmp/t/bin/vgpu list-gpus | head -3
   ```
3. Same workflow, `repository` = `pypi`, `publish` on; approve the `pypi` environment. Check https://pypi.org/project/pantheonsim/ and
   run `pip install pantheonsim` the same way. The one run uploads both wheels, `pantheonsim` and `pantheonsim-cu12`.
4. A version cannot be re-uploaded. A mistake means a new patch version.

## 5. After PyPI is live

1. In the README's install table and the pip paragraph of [install.md](../install.md), change the status from "not yet on PyPI" to live.
2. Tell me; the packaging docs' status column (packaging.md) gets the same change.

## 6. conda-forge (on hold until you lift the hold on external repositories)

The recipe is `packaging/conda/recipe/` (version and sha256 are those of `v0.2.2`; `recipe-maintainers` are the GitHub accounts
`saqibkh` and `maheenkhalid96`, both exist; conda-forge asks every maintainer to accept the invitation to the feedstock team).

1. Fork `conda-forge/staged-recipes`. Copy `packaging/conda/recipe/` to `recipes/pantheonsim/` (all four files).
2. `conda-smithy recipe-lint recipes/pantheonsim` and fix what it reports.
3. Open the pull request with the text below. Its CI builds `linux-64` without CUDA; merge creates `pantheonsim-feedstock`.
4. In the feedstock add the CUDA variants and watch the first CUDA build (packaging.md, "Submitting to conda-forge", step 4).

Pull request text:

> **Add pantheonsim**
>
> PantheonSim is a CPU simulator of NVIDIA and AMD GPUs: CUDA and HIP programs built with the real nvcc or hipcc run unmodified against
> it on a machine with no GPU, and their results are checked for bit accuracy. Apache-2.0, source built from the GitHub release tarball,
> no vendored binaries. The recipe's test runs a CUDA vector-add under `vgpu`.
>
> - [ ] Checked that the license is Apache-2.0 and the license files are in `license_file`
> - [ ] Tests pass locally (`conda build`) and the recipe lints
> - [ ] Maintainers have accepted the feedstock team invitation

## 7. Each later release

Bump `CMakeLists.txt`, tag, then run the dry run, TestPyPI, PyPI steps above with the new tag. For conda-forge the feedstock's bot
opens the update; until the feedstock exists, update `version` and `sha256` in the recipe.
