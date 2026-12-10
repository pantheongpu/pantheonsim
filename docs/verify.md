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
unpacks anything. The action does not verify the attestation itself; to check
one by hand, do the above on the tarball.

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
