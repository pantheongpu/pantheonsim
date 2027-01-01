# License check (version 2)

Turbo mode needs a valid license file. Simple mode is the open engine: it needs no license and never reads one.

The check is offline. It reads local files only, verifies an Ed25519 signature with a public key compiled
into the binary, and uses the machine's own clock (UTC). There is no license server and no network call, so
it works on air-gapped hosts.

Version 2 adds three things to the signed file: the machines it may run on, an issue date and license id, and
a guard against a clock that was set back. The aim is to stop casual sharing and to make a leaked file
traceable. It is not copy protection: see [What it stops and what it does not](#what-it-stops-and-what-it-does-not).

Selling is gated on an employment-law check (`docs/plan.md`). This code, the keys in `tests/keys/` and
this page do not authorise any sale or issue of a license to anyone.

## Behaviour

| Situation | Result |
| --- | --- |
| `--mode simple` (or no `--mode`) | Runs. No license, machine id or state file is read or written, even if the license file is bad. |
| `--mode turbo`, valid license | Runs. One line on stderr names the licensee (below). Today's date is recorded in the state file. |
| `--mode turbo`, license missing, malformed, tampered, signed by another key, version 1, expired, for another machine, not allowing `turbo`, or the clock is set back | Nothing runs. One line on stderr says why and names the file. **Exit code 3** (2 is a usage error, 1 a failure to start `vgpu`). |

The license is looked up in this order: `--license <file>` (or `--license=<file>`), the environment variable
`VGPU_ENTERPRISE_LICENSE`, then `$XDG_CONFIG_HOME/pantheonsim-turbo/license`, else
`~/.config/pantheonsim-turbo/license`; for these two, when the file does not exist but the same path under the
product's old name (`pantheonsim-enterprise`) does, that one is read, so installs from before the rename keep their
license. The flag is consumed by the wrapper and never passed to `vgpu`;
like `--mode` it counts only before the first `vgpu` argument (`docs/modes.md`).
A path named by flag or variable that cannot be read is an error about that path; a missing default file
says where it looked.

### Who the license belongs to

Every turbo run prints this on stderr before the turbo notice, so the licensee is in every log:

```
vgpu-enterprise: turbo mode licensed to Acme Corp (license PS-2027-0007, expires 2027-12-31)
```

Stdout is never touched. `VGPU_QUIET` hides the line, like the turbo notice.

`vgpu-enterprise [--license <file>] --license-info` prints every field, this machine's id and whether turbo
mode would run here (`turbo mode: allowed`, or `refused:` and the reason). It exits 0 or 3, runs nothing
and writes nothing.

### Two commands

`--machine-id` and `--license-info` are commands of the wrapper only when they come before the first `vgpu`
argument. After it they are passed on untouched, so a wrapped program may have options of the same name.

## File format

Plain text, one `key=value` line per field (split at the first `=`; blank lines and `#` lines are ignored).
The last line is the signature.

```
version=2
id=PS-2027-0007
customer=Acme Corp
issued=2026-12-01
expires=2027-12-31
modes=simple,turbo
machines=5f0c1d6a2b7e4c3d9a8b7c6d5e4f3a2b,0a1b2c3d4e5f60718293a4b5c6d7e8f9
signature=<128 hex digits>
```

* `version`: `2`. Any other version is refused, not guessed at.
* `id`: the issuer's number for this license. Free text. With `customer` it identifies a leaked file.
* `customer`: free text, shown in the turbo line, `--license-info` and error messages.
* `issued`: `YYYY-MM-DD` (UTC), the day the file was signed.
* `expires`: `YYYY-MM-DD`. The license is good through the whole of that day (UTC).
* `modes`: comma-separated list of `simple` and `turbo`. Turbo mode needs `turbo` in it.
* `machines`: the word `any` (a site or trial license: runs on every machine), or a comma-separated list of
  1 to 16 machine ids. The field is required. A license for any machine says so in signed text; it is never
  the result of leaving something out.
* `signature`: Ed25519 (RFC 8032) over every byte of the file before the `signature=` line, as 128 hex
  digits. Any edit to the signed text, including whitespace, makes the signature invalid.

Each field appears once. Unknown fields are allowed (they are signed like the rest). A date is exactly four
digits, `-`, two digits, `-`, two digits. A line with a control character (a NUL, a tab, an escape) is refused.

What the signature covers, precisely: every byte from the start of the file to the end of the line before
`signature=`. So `version` is signed, and a field cannot be added, removed, moved or repeated. Three things
are not signed and change nothing that is read: line ends after the signature line, a missing final newline,
and the case of the signature's hex digits. Anything else after the signature line is refused. The file is
read up to 64 KiB; a larger one is refused.

**Version 1 files are refused**, with a message that says to ask for a new file. Version 1 had no machine
field, id or issue date, so accepting it would let an old file skip every check added here. No version 1
license was ever issued to a customer.

## Machine id

`vgpu-enterprise --machine-id` prints 32 hex digits. The customer runs it on each machine and sends the
output; the issuer puts the ids in `machines`.

The id is BLAKE2b (16 bytes) of a fixed salt and the content of `/etc/machine-id` (else
`/var/lib/dbus/machine-id`). The salt is `pantheonsim-enterprise machine id 1`: it keeps the product's old name on purpose,
because every issued license lists ids hashed with it, and a new salt would make them all fail (`tests/license_test.cpp`
pins the hash of one id). The raw machine id never leaves the machine and cannot be worked out from
the hash. No hardware is probed: no MAC address, disk serial or DMI field (those need root or change with
ordinary maintenance).

What that means in practice:

| Case | What happens |
| --- | --- |
| Normal Linux install | The id is made at install time and stays until reinstall. Hardware changes do not change it. |
| Reinstalled machine | New id. The customer needs a new license file. |
| VM | The guest has its own `/etc/machine-id`. A license names the guest, not the hardware under it. |
| Cloned VM or disk image | Clones keep the same `/etc/machine-id` unless the image was prepared properly (emptied, so first boot makes a new one). **Every clone then has the same id and one license covers all of them.** The check cannot see this. |
| Container | The id is the container's `/etc/machine-id`. Many images have none or an empty one: a machine-bound license is then refused with a message that says so. Mount the host's file read-only (`-v /etc/machine-id:/etc/machine-id:ro`) to bind to the host, or use a `machines=any` license. An image that ships a fixed machine-id gives every container the same id. |
| No `/etc/machine-id` at all | `--machine-id` exits 1. Only `machines=any` licenses work. |

The id is made from the first line of the file (at most its first 4096 bytes). A file that is empty, not a
regular file, or holds the word `uninitialized` counts as no machine id.

## Clock guard

Without a server nothing can prove what day it is. Two cheap checks catch a clock that was plainly set back:

1. **Issue date.** A clock more than one day before `issued` is refused.
2. **Last run.** After each allowed turbo run the date is written to
   `$XDG_STATE_HOME/pantheonsim-turbo/license-state`, else
   `~/.local/state/pantheonsim-turbo/license-state` (one line, `last-seen=YYYY-MM-DD`). A clock more
   than one day before that date is refused. When that file does not exist, the date is read from the same path under
   `pantheonsim-enterprise` (the product's old name); it is always written under `pantheonsim-turbo`.

Both run before the expiry check. The spare day covers a clock that is slightly off or stepped back by time
synchronisation around midnight UTC.

The state file is a convenience for the check, never a requirement:

* Missing, unreadable, not writable, garbage inside, no `HOME`: turbo runs as if there were no state file.
  Nothing is printed.
* It is written at most once a day (only when the date moves forward) and through a rename, so parallel
  runs do not corrupt it.
* It is read only if it is a regular file (never through a link) and only its first line. It is written only
  into a real directory that belongs to the user running the program, through a new temporary file that is
  never opened through a link. So a run as root with another user's `HOME` (`sudo -E`), or a state directory
  that someone else can write to, cannot be steered into writing over another file; in those cases the date
  is simply not recorded.
* `XDG_STATE_HOME` and `HOME` count only when they are absolute paths (the same holds for
  `XDG_CONFIG_HOME` and the license lookup). Nothing is read or written under the current directory.
* It is per user account, plain text and unsigned. It only ever holds a date on which the license was valid,
  so it never holds a date after `expires`.
* If the clock was wrong in the future for a while and is right again, turbo is refused until the state file
  is deleted. The error message names the file and says so.

## What it stops and what it does not

It stops, or makes visible:

* **Editing a license**: any changed byte (customer, dates, machines, modes) breaks the signature.
* **Making one**: needs the private key, which is not in this repository or in the binary.
* **Passing a machine-bound file to a colleague or another company**: it is refused on a machine whose id is
  not in the list.
* **Running past the expiry by setting the clock back**, done the lazy way: the last-run date, and for a long
  step back the issue date, refuse it.
* **Anonymous leaks**: the customer name and license id are in the file in clear text, on stderr of every
  turbo run and in `--license-info`. A file found in the wild says whose it was.

It does not stop a determined user. In plain words:

* **The engine can be run without the wrapper.** This is the shortest way round and needs no skill: the
  license is checked only by `vgpu-enterprise`. The `vgpu` binary and the libraries beside it turn turbo on
  when they see `VGPU_ENTERPRISE_MODE=turbo` in the environment, and anyone can set that and run `vgpu`
  (or a program linked to the libraries) directly. The wrapper itself cannot be talked into it: it always
  overwrites that variable with the mode it was asked for, so `--mode simple` never passes `turbo` on, and
  `--mode turbo` never skips the check. An offline check in a separate program cannot do more than this.
* **The binary can be patched.** The check is a few branches in a program the customer holds. Someone who
  removes them, or swaps the public key in the binary for their own, has turbo with no license. Nothing
  offline prevents this.
* **The machine id can be copied.** Anyone with root, or with an unprivileged user namespace, can put another
  machine's `/etc/machine-id` in place and the id matches. Cloned images do this by accident.
* **The clock guard can be reset.** Deleting the state file, pointing `XDG_STATE_HOME` or `HOME` elsewhere,
  or using another user account removes the last-run date. The issue date check remains, so the clock can
  still be set back to any day between `issued` and `expires`, and an expired license then runs for as long
  as the clock is held there. A machine that keeps a false clock breaks other things (TLS, builds, logs),
  but the machine's clock need not be touched: the wrapper is an ordinary dynamically linked program, so a
  preloaded library that answers the time call for this one process (`LD_PRELOAD`, as `faketime` does) gives
  it any date at no cost to the rest of the machine. The same trick can hand it another `/etc/machine-id`.
  (Reasoned from how the program is linked; not tried here.)
* **A `machines=any` license runs anywhere.** If it leaks, anyone can use it until it expires. Only the name
  in the output points back to the source. Issue these with short expiry dates.
* **The traceable line can be hidden.** `VGPU_QUIET=1` or `2>/dev/null` removes it from logs. The name
  cannot be removed from the file itself without breaking the signature.
* **No revocation.** There is no server, so a license cannot be withdrawn before its expiry date. Short
  expiry dates and renewal are the only control.

So: honest customers are kept honest, sharing takes deliberate effort, and a leaked file names its owner.
Anything stronger needs a server or hardware, which this product does not use by design
(air-gapped hosts, `ARCHITECTURE.md`).

## Issuing a license (signing tool)

`tools/sign_license.cpp` builds as `sign-license` (target `sign-license`; it is not shipped to customers):

```
sign-license --key <private-key-file> --id PS-2027-0007 --customer "Acme Corp" \
             --expires 2027-12-31 --machines <id>[,<id>...] -o license
sign-license --key <private-key-file> --id PS-2027-0008 --customer "Acme Corp (trial)" \
             --expires 2027-01-31 --machines any -o license
sign-license --key <private-key-file> --public      # print the matching public key
```

* `--id`, `--customer`, `--expires` and `--machines` are required. `--machines` has no default on purpose:
  the issuer must type `any` to make a license that is not bound to machines.
* `--issued YYYY-MM-DD` defaults to today (UTC). `--modes` defaults to `simple,turbo`.
* The tool refuses a bad date, an expiry before the issue date, more than 16 machine ids, and anything that is
  not a machine id as `--machine-id` prints it.
* It only writes version 2 files.

Steps for a machine-bound license: the customer runs `vgpu-enterprise --machine-id` on each machine and sends
the lines; the issuer signs; the customer saves the file to `~/.config/pantheonsim-turbo/license` and
checks it with `vgpu-enterprise --license-info`. Keep a record of each `id`, customer and machine list:
that record is what makes a leaked file traceable.

The private key file holds the 32-byte seed as 64 hex digits. The real one is generated and kept **off this
repository** (`.gitignore` blocks `private-key*` and `*.pem` as a backstop). To make a release build, pass its
public key at configure time:

```
cmake -B build -DVGPU_LICENSE_PUBLIC_KEY=<64 hex digits>
```

Without it, the build uses the **test key** and CMake warns. `tests/keys/` holds a test-only pair
(`test-private-key.hex`, `test-public-key.hex`) and a second test key (`other-private-key.hex`) for the
wrong-key case. Their seeds are public, so a build that trusts the test key accepts licenses anyone can
forge: never ship one. The license tests are registered only for a build with the test key.

## Vendored crypto: Monocypher

No cryptography is written here. `third_party/monocypher/` holds four unmodified files of
[Monocypher](https://monocypher.org) 4.0.2 (Loup Vaillant and contributors), fetched from
`https://github.com/LoupVaillant/Monocypher` at tag `4.0.2` (`src/monocypher.{c,h}` and
`src/optional/monocypher-ed25519.{c,h}`; the optional file adds standard Ed25519 with SHA-512, which the
core file, using BLAKE2b, does not). Only `crypto_ed25519_check` (the check), `crypto_blake2b` (the machine
id) and `crypto_ed25519_sign` and `crypto_ed25519_key_pair` (the signing tool) are used.

Licence: dual, 2-clause BSD or CC-0 (the author's choice; `third_party/monocypher/LICENCE.md`). Both allow
redistribution in source and binary form, commercial use included; BSD asks that the copyright notice and
disclaimer are kept in source (they are) and reproduced with a binary distribution (ship `LICENCE.md`
beside the binary, or choose CC-0). `license_unit` checks the vendored code against RFC 8032 test vector 1.

Pinned SHA-256 (also in `third_party/monocypher/SHA256SUMS`, checked by the `vendored_monocypher` test):

```
02174117935699d418443c75a558a287deb06ef8cf7c1adced61d9047d2f323d  monocypher.c
fcaf6ed771358bb4f40fba016f6518ae86ec02b1b877d2cc35ad92d3a26fd7b3  monocypher.h
97d581639dfa72be08a6d57deb7d79b736be001cb416819cab196d22559d242b  monocypher-ed25519.c
3a3035181f991a158d0e1c7567258f0bae8ba0f1f23c5512b4a1db1b3c9730ce  monocypher-ed25519.h
a5781770269d2516e52ba4863f790c10a16da4089a1e81823aee19ff1e9026b0  LICENCE.md
```

To update: fetch the new tag, review the diff, replace the files, rewrite `SHA256SUMS` and this list.

## Tests

`tests/license_test.cpp` (ctest `license_unit`) checks the two pure functions with the date, machine id and
last-run date passed in: valid, last day, expired; tampered field, expiry, machine list and signature; a field
added, repeated, moved or put after the signature; every truncation and one-bit change of a good file (refused,
or read to the same fields); a corpus of malformed files, unsigned and signed; dates in one spelling only, the
spare day across month, year and leap-day ends; wrong
key; mode not allowed; machine in a list, not in it, unknown; the machine id hash and the `machines` syntax;
clock before the issue date and before the last run, with the spare day; version 1 and unknown versions;
malformed files; missing files; the RFC 8032 vector.

`tests/license_tests.sh` (ctest `license_wrapper`) checks the wrapper on the real host: flag, variable and
default path, the lookup order, simple mode needing none and writing no state, exit code 3 for every refusal,
a license for another machine refused and one that lists this machine accepted (the host's real id; skipped
with a note on a host with no `/etc/machine-id`), the licensee line on stderr with stdout untouched,
`--license-info`, the state file written, a last-run date in the future refused, a garbage, missing or
read-only state location not breaking turbo, an endless (`/dev/zero`), oversized or directory license path
refused and a license read from a pipe accepted, a state file that is a link to an endless file or a FIFO, a
link planted at the temporary name, a state directory that is a link, a relative state path, a machine-id
file with no newline, a second line, a million bytes or nothing in it (in a mount namespace; skipped with a
note where the host allows none), the signer's required fields, the signer's key matching the
compiled one, and no network (the binary imports no socket calls, and turbo mode runs inside an empty
network namespace where the host allows one).

`tests/sanitize.sh` (a step of the `build` workflow, not a ctest) builds the wrapper, this check and the
signing tool with AddressSanitizer and UndefinedBehaviorSanitizer and runs both test files and
`tests/run_tests.sh` on them. Any sanitizer report fails the step. Leaks are not looked for.

Not tested: a real clock change (the tests pass dates in, or write the state file), containers, cloned
images, a run as root with another user's `HOME` (the owner test on the state directory needs two accounts),
and a preloaded library that fakes the clock.
