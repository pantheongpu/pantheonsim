# Verifying a release

From v0.2.2 on, the release tarballs and the container images carry a GitHub
build provenance attestation. It is a statement, signed with a short-lived
[Sigstore](https://www.sigstore.dev/) certificate and stored by GitHub, that a
file with this exact SHA-256 digest was built by a named workflow of
`pantheongpu/pantheonsim`, at a named commit and ref. Releases before v0.2.2
have none; their `.sha256` files only catch a damaged download.

An attestation is provenance, not a maintainer's signature, and not a review of
the code: it tells you the file came from this repository's release workflow
and was not swapped afterwards, so you can decide whether to trust that.

## A release tarball

You need the [GitHub CLI](https://cli.github.com/) (`gh`, version 2.49 or newer).

```bash
gh release download v0.2.2 -R pantheongpu/pantheonsim -p 'pantheonsim-0.2.2-linux-x86_64-ubuntu24.04-cuda12.6-*'
gh attestation verify pantheonsim-0.2.2-linux-x86_64-ubuntu24.04-cuda12.6-*.tar.gz --repo pantheongpu/pantheonsim
```

It prints `Verification succeeded!` with the workflow and commit that built the
file, and exits non-zero if the file has no attestation from that repository or
was changed. To insist on the release workflow and a tag, add
`--signer-workflow pantheongpu/pantheonsim/.github/workflows/release-binaries.yml`
and `--source-ref refs/tags/v0.2.2`.

The `.sha256` beside each tarball is checked by the GitHub Action before it
unpacks anything. It comes from the same place as the tarball, so it only
catches a damaged download. The action can also check the attestation, with its
`verify-attestation` input (next section).

## In the GitHub Action

After the sha256 check, the action runs

```bash
gh attestation verify <tarball> --repo <repository> \
  --signer-workflow <repository>/.github/workflows/release-binaries.yml
```

on the prebuilt tarball, where `<repository>` is the repository the action was
taken from. A tarball that fails is not used: the action warns and builds the
simulator from source. The `verify-attestation` input sets when this runs:

| Value | Behavior |
| --- | --- |
| `auto` (default) | Checks when `gh` (2.49 or newer) and a token are available and the assets do not come from `PANTHEONSIM_PREBUILT_URL`; otherwise it says so in a notice and uses the sha256 check alone. A failed check refuses the tarball, with one exception: a release before 0.2.2 has no attestations, so when the lookup answers HTTP 404 for such a release, the tarball is used on its sha256 alone, with a notice. |
| `true` | Requires the attestation. A missing `gh`, a missing token, no attestation (for any version) or a failed check refuses the tarball. A mirror does not skip the check; it is made against the repository's attestations. |
| `false` | Checks the sha256 only. |

For a release from 0.2.2 on, `auto` treats a 404 as a failure, because such a
release is expected to be attested. Anything other than a 404 (a bad
signature, another repository or workflow, a network error, a rate limit) refuses
the tarball in every mode except `false`.

`PANTHEONSIM_REPO` names another repository (a fork) whose releases and
attestations the action uses in place of its own; the repository's checks of this
input use it.

The output `prebuilt-verified` is `sha256` or `sha256+attestation` for a
prebuilt simulator that was used, and empty otherwise. The step log says the
same.

The check needs the runner to reach `api.github.com` and the Sigstore trust
root. A container job without `gh` gets `sha256` under `auto` (and builds from
source under `true`).

## A container image

```bash
gh attestation verify oci://ghcr.io/pantheongpu/pantheonsim:0.2.2 --repo pantheongpu/pantheonsim
```

The same command works for the `-cuda13.0` and `-cuda12.8` tags.

## What it does not tell you

- That the source is free of bugs or malicious code: it names the commit, and
  you can read that commit.
- Anything about a build you made yourself, or a tarball from another source.
- Anything on a runner that was already compromised when it built the file:
  provenance says where, not how well that place was protected.
