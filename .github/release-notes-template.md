<!-- Template for the notes of a release. Copy it, fill in the top, keep the last section as it is,
     and use it with: gh release create vX.Y.Z --notes-file <file> --title vX.Y.Z -->
Changes since vPREVIOUS: what a user would notice, grouped as in earlier releases.

## Verify what you download

Tarballs and container images of this release have a GitHub build provenance attestation
(Sigstore-signed; it says which workflow and commit built the file, it is not a maintainer's signature):

```bash
gh release download vX.Y.Z -R pantheongpu/pantheonsim -p 'pantheonsim-X.Y.Z-linux-x86_64-ubuntu24.04-cuda12.6-*'
gh attestation verify pantheonsim-X.Y.Z-linux-x86_64-ubuntu24.04-cuda12.6-*.tar.gz --repo pantheongpu/pantheonsim
gh attestation verify oci://ghcr.io/pantheongpu/pantheonsim:X.Y.Z --repo pantheongpu/pantheonsim
```

The `.sha256` beside each tarball only catches a damaged download. More in [docs/verify.md](https://github.com/pantheongpu/pantheonsim/blob/vX.Y.Z/docs/verify.md).
