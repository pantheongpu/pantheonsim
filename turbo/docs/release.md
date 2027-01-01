# Releases

The one deliverable is a prebuilt tarball, `pantheonsim-turbo-<version>-linux-x86_64.tar.gz`. The `release` workflow
(`.github/workflows/release.yml`) builds it, checks it, signs the checksum file and attaches the files to a release of this
**private** repository. Nothing is published anywhere else. Customers have no access to the repository: the owner hands them the files.

Status: the workflow has run as a **dry run** (2026-11-19, test license key, unsigned). It has **never published**: there is no tag
and no release. "What is tested" lists what the dry run covered and what is still unrun. Releasing does not authorise a sale
(`docs/license.md`, `turbo/docs/plan.md`).

## What the workflow does

1. Reads the version from `CMakeLists.txt` and, on a tag, fails unless the tag is `v<version>`.
2. Builds once with `scripts/portability/build-baseline.sh` on Rocky Linux 8 (glibc 2.28), the same build the `portability` workflow
   tests, including its check that no file needs a newer glibc. There is no second build.
3. `scripts/release/pack.sh` repacks that build as the customer tarball and writes `SHA256SUMS`. It adds the installer and licence
   texts and leaves out `sign-license` and the smoke program.
4. `scripts/release/check-in-distro.sh` runs in `rockylinux:8` and `ubuntu:24.04`: verifies the checksum, unpacks, runs `install.sh`
   into a prefix, checks `vgpu-enterprise --version` against the version, then runs `scripts/portability/run-on-distro.sh` on the
   installed files (loader lints, the smoke program in simple and in turbo mode).
5. `scripts/release/sign.sh` signs `SHA256SUMS` (see "Signing key"). Without the secret it prints a notice and goes on unsigned.
6. Unless it is a dry run, `scripts/release/publish.sh` creates the release `v<version>` with the tarball, `SHA256SUMS`,
   `SHA256SUMS.sig` and the notes from `docs/release-notes/<version>.md`. It uses `curl` and the GitHub API, because not every
   runner of the pool has `gh`. It never creates a tag and never overwrites an existing release. The release is a draft until every
   file is attached; on a failure the draft is deleted.

A manual run is a **dry run** by default: steps 1 to 5 run, nothing is published, and the tarball is in the run's `release` artifact for
seven days.

## Version

The version is written in one place: `project(pantheonsim_turbo VERSION x.y.z ...)` in `CMakeLists.txt`.
`vgpu-enterprise --version` prints `vgpu-enterprise x.y.z` and then the engine's own version line. The tag must be `vx.y.z`.
The tarball's `VERSION` file also records the commit, the engine commit and which license key the build trusts.

## Settings the owner must add (none are in the repository)

| Name | Kind | Without it |
| --- | --- | --- |
| `RELEASE_LICENSE_PUBLIC_KEY` | repository variable (a public key, not a secret) | The build trusts the **test** license key, whose private half is in this repository. Only a dry run is allowed; publishing fails. |
| `RELEASE_SMOKE_LICENSE` | repository secret | Must be set together with the variable above: it is the turbo license the check uses on a production build. |
| `RELEASE_SIGNING_KEY` | repository secret | The release is published **unsigned**, with a notice in the run and a line in the release notes. |

### License key (for turbo licenses)

This is the key pair of `docs/license.md`. Do this on a machine you trust, outside any clone of the repository.
`sign-license` is in the `portable` artifact of a `portability` run (`gh run download <run-id> -n portable`).

```
od -An -tx1 -N32 /dev/urandom | tr -d ' \n' > private-key.hex       # the private key: keep it offline, with a backup
sign-license --key private-key.hex --public                         # prints the public key, 64 hex digits
gh variable set RELEASE_LICENSE_PUBLIC_KEY --repo pantheongpu/pantheonsim-turbo --body <those 64 hex digits>
sign-license --key private-key.hex --id RELEASE-CHECK --customer "PantheonGPU release check" --machines any --expires <date> -o ci-license
gh secret set RELEASE_SMOKE_LICENSE --repo pantheongpu/pantheonsim-turbo < ci-license
```

The check license only lets the workflow run the turbo smoke test. When it expires the release workflow fails at that step: issue a
new one. On a production build the workflow also checks that a license signed with the test key is refused.

### Signing key (for `SHA256SUMS`)

Tool: `ssh-keygen -Y sign` with an Ed25519 key. Reason: OpenSSH 8.0 or newer is already on the runner and on every system the product
supports (RHEL 8 included), so neither side installs anything; minisign would be a new package for customers, and the vendored
Monocypher would need a verify tool of our own that customers would have to trust.

```
ssh-keygen -t ed25519 -N '' -C pantheongpu-release -f release-signing-key
gh secret set RELEASE_SIGNING_KEY --repo pantheongpu/pantheonsim-turbo < release-signing-key
echo "pantheongpu-release namespaces=\"pantheonsim-turbo\" $(cut -d' ' -f1,2 release-signing-key.pub)" > scripts/release/allowed_signers
```

* The key has no passphrase (`-N ''`): the workflow cannot type one. Its protection is where it is kept. Move `release-signing-key`
  to offline storage and delete the working copy. `.gitignore` blocks `release-signing-key*` as a backstop.
* Commit `scripts/release/allowed_signers` (the public half). The workflow verifies every new signature against it and fails if the
  secret and this file are not a pair. A secret without this file also fails.
* Send `allowed_signers` to each customer once, by a different route than the tarball (with the contract or the license file). A key
  fetched from the same place as the download proves nothing.
* The workflow writes the key to a private temporary file for `ssh-keygen`, deletes it when the step ends, and never prints it.
* To replace the key: make a new pair, update the secret and `allowed_signers`, and send customers the new file. Old releases stay
  verifiable with the old line; keep it in the customers' file if they still use old tarballs.

## What is in the tarball

```
pantheonsim-turbo-<version>-linux-x86_64/
  README.md                 install, verify and run, for the customer
  USER-GUIDE.md             the full customer guide (turbo/docs/user-guide.md)
  LICENSE.txt               the commercial terms: PLACEHOLDER (see below)
  THIRD_PARTY_NOTICES.md    the open-source components inside and their licenses
  licenses/                 the full licence texts those notices name
  VERSION                   version, commit, engine commit, license key kind
  install.sh                copies the product to a prefix; no root, no network
  bin/vgpu-enterprise       link to the binary below
  bin/vgpu-turbo            the same link under the product's new name (the binary is still vgpu-enterprise)
  lib/pantheonsim-turbo/
    vgpu-enterprise         the product (mode switch, license check)
    vgpu                    the engine CLI, with the turbo layer
    shim/                   the libraries a CUDA or ROCm program loads
    bin/                    vgpu-ptxas (what `vgpu run` points Triton at), nvidia-smi, nvcc and the other drop-in tools
```

The sources of the text files are in `scripts/release/tarball/`; `pack.sh` copies the licence texts from `engine/` and `third_party/`.

* **`LICENSE.txt` is a placeholder.** It says so in its first line and grants nothing. The real terms must come from the owner's
  lawyer. While the placeholder is there, the workflow prints a warning and marks the release notes.
* **Third-party notices.** The engine is Apache-2.0: its licence text ships, and `THIRD_PARTY_NOTICES.md` states that PantheonGPU
  modified it (Apache-2.0 section 4). Monocypher's licence asks for its notice with a binary: `licenses/Monocypher-LICENCE.md`. The rest
  (METIS, the Joe-Kuo numbers, the header and register sources) follows the engine's own notices file. The list was written from the
  repository's notices, not reviewed by a lawyer.
* Not shipped: `sign-license`, test keys, the smoke program, any NVIDIA or AMD library, any compiler.

Measured (version 0.0.1, no link-time optimisation):

| | First dry run | With each library once and the executables stripped (2026-11-19, `turbo/docs/build-performance.md`) |
| --- | --- | --- |
| The tarball | 66,178,097 bytes (63 MiB), 115 entries | 27,806,093 bytes (26.5 MiB), 158 entries |
| Unpacked | 194.6 MB | 82.4 MB |
| `vgpu` | 10,546,568 bytes, not stripped | 8,087,000 bytes, stripped |
| `vgpu-enterprise` | 210,720 bytes, not stripped | 179,696 bytes, stripped |
| `shim/` | 92 regular files, 183.8 MB (45 different contents, 74.0 MB), stripped | 45 libraries (74.1 MB) and 90 links to them, stripped |

Two things the first listing showed, both changed since in `build-baseline.sh`:

* **Each library ships once.** `shim/` held every library two or three times, because the build followed the version links
  (`cp -rL`). Now a library is one file under its real name (`libamdhip64.so.6.4`) and its other names are links to it in the same
  directory. `pack.sh` (`cp -a`, `tar`) and `install.sh` (`cp -RP`) keep them links. The `portability` build ships the same layout.
* **The release strips `vgpu` and `vgpu-enterprise`** (`RELEASE=1`, which only the `release` workflow sets). The symbols of every
  shipped file are first saved to `portable-debug.tar.gz` (`objcopy --only-keep-debug`; the stripped file names its symbol file in
  `.gnu_debuglink`). The workflow keeps it as the `debug-symbols` artifact for 90 days and never ships it: download it before it
  expires for a release that went to a customer. The build has no `-g`, so the file holds function names, not line numbers. Stripping
  leaves the dynamic symbols, which is all the engine reads of itself at run time (`dladdr` for its own path).

## Cutting a release

Checklist:

1. `main` is green: `turbo`, `workloads`, and a `portability` run on the commit to release.
2. Turbo with a real card was run by hand (`turbo/card-run/`, see `turbo/docs/testing-and-ci.md`). No workflow covers it.
3. Set the version in `CMakeLists.txt`. Write `docs/release-notes/<version>.md` from `turbo/docs/release-notes/TEMPLATE.md`. Merge both.
4. `LICENSE.txt` holds the real terms, and the three settings above exist. (Until then only dry runs are possible, or unsigned releases.)
5. Dry run: `gh workflow run release --repo pantheongpu/pantheonsim-turbo --ref main`. Read the run summary: the file list,
   the checks in both images, signed or not. Download the `release` artifact and look inside if anything is new.
6. Tag the same commit and push the tag. The tag starts the real run:
   `git tag v<version> <commit> && git push origin v<version>`
7. When the run ends, open the release, download the three files, and verify them as a customer would (next section).
8. Send the customer the three files, and `allowed_signers` and their license file by a separate route.

The two jobs can land on different runners of the pool. If the publish job fails after a good build (for example a missing tool on
that runner), use "Re-run failed jobs": the tarball is kept as an artifact, so nothing is rebuilt. A whole dry run took about
46 minutes on a burst runner: 17 for the build, 29 for the checks in the two images. A wrong release is deleted by hand (`gh release delete v<version>`) and the version is
not reused for different bytes: bump it.

## How a customer verifies and installs

The same text is in the tarball's `README.md`; `USER-GUIDE.md` (`turbo/docs/user-guide.md`, kept true to the code by `tests/user_guide_test.sh`) has the rest.

```
sha256sum -c SHA256SUMS
ssh-keygen -Y verify -f allowed_signers -I pantheongpu-release -n pantheonsim-turbo -s SHA256SUMS.sig < SHA256SUMS
tar -xzf pantheonsim-turbo-<version>-linux-x86_64.tar.gz
cd pantheonsim-turbo-<version>-linux-x86_64
./install.sh --prefix "$HOME/.local"
vgpu-enterprise --version
```

The first command must print `OK`, the second a line starting with `Good "pantheonsim-turbo" signature`. `install.sh` needs no
root and no network. It copies the product to `<prefix>/lib/pantheonsim-turbo`, links `<prefix>/bin/vgpu-enterprise` and `<prefix>/bin/vgpu-turbo`,
removes an install from before the rename (`lib/pantheonsim-enterprise`, `share/doc/pantheonsim-enterprise`), and puts the
user guide and the licence texts in `<prefix>/share/doc/pantheonsim-turbo`. Before it replaces an older version it runs the new binary once, so a
system with a glibc older than 2.28 gets an error and keeps what it had. The license file for turbo mode goes in
`~/.config/pantheonsim-turbo/license` (`docs/license.md`).

## What is tested

* Dry run 44477230301 (branch `r3-release-run`, test key, no signing secret) passed end to end: version check, build with the
  glibc check, pack, then in `rockylinux:8` and `ubuntu:24.04` the checksum, the file checks, `install.sh` to a prefix,
  `--version`, the loader lints and the smoke program in simple and in turbo mode. The publish job checked the checksum again,
  printed the "not signed" notice and the placeholder-license warning, and skipped the release step. The artifact was downloaded
  and its file list compared with the layout above; no `sign-license`, smoke program or key file is in it, and the bytes of the
  two test private keys are not in it.
* The first runs failed four ways, all fixed: a runner without `gh`; `rockylinux:8` has no `find`, and the "must not ship" check
  passed without it having run; `--version | head -1` killed the script through SIGPIPE; `/etc/os-release` overwrote `VERSION`.
* Checked on a workstation only: `sign.sh` signs and verifies with a throwaway key and fails on a missing or mismatched
  `allowed_signers`; `publish.sh` passes `shellcheck`, and its JSON quoting and its reading of the API's answer were tried on sample
  text.
* Never run: a real (not dry) run, so `publish.sh` against the API, the tag check and the notes check; signing inside the workflow;
  the production-key path (the refusal of a test-key license, the check license). Two builds of one commit were not compared byte
  for byte.
* The build is not link-time optimised and not profile-guided. Both were measured (`turbo/docs/build-performance.md`): neither is on.
