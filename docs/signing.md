# Production signing

Ignition signs runtime cores with Ed25519. In this repository the CLI entry
point is `ignition-core` (or `python -m ignition`); in
[`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes)
it is `ignition`. Source builds contain no embedded publisher profiles: supply
one with `--publisher-keys`, import one during CLI or desktop acquisition, or
stamp profiles into a distribution build
([runtime core protection](runtime-core-design.md#publisher-authentication-and-executable-access)).

Publisher profiles verify signatures without establishing identity. Flare
verifies identity via `publisher.json` at the root of the core's official source
repository, and execution requires first-use namespace acceptance. Private keys
never belong in source control, cores, or profiles. CLI and Windows desktop
clients can review and import a public profile at a core's acquisition commit
after verifying signed metadata, requiring the exact namespace and persisting
the profile without accepting execution
([CLI acquisition](cli-design.md#downloading-published-cores),
[desktop acquisition](../flare-winui/README.md#use)).

## Publish the verification key

Upload `publisher.json` unchanged to the root of every official source
repository. On every online load, Flare fetches
`<official source>/resolve/main/publisher.json` and requires the signing key to
appear under the publisher namespace. Because the file is a list, retaining
prior profiles keeps existing signed cores valid across rotation while removing
a profile revokes that key everywhere; an omitted key fails loads everywhere,
whereas an absent file leaves identity unverified and requires
`--publisher-keys`. Each repository should also carry the license file named in
its model card front matter; export records the license name and link, Flare
displays both before acceptance, and entering the exact namespace agrees to
those terms.

## Create and rotate a key

Run key creation in an interactive terminal:

```sh
.venv/bin/ignition-core keygen \
  --directory ~/.config/flare/signing/example-publisher \
  --name 'Example Publisher' --namespace example-publisher
```

This writes an encrypted Ed25519 PKCS#8 PEM key (`signing-key.pem`) and public
`publisher.json` into a fresh directory (never overwriting an existing
directory), with POSIX modes `0700` on the directory and `0600` on both files.
Passphrases require at least 16 UTF-8 bytes with confirmation, read only from an
interactive TTY prompt that refuses non-hidden input (for both key creation and
signing). Rotate keys by generating into a distinct directory and distributing
the replacement public profile; prior cores still require their original public
key, and acceptance binds to key fingerprint and namespace. Revoke a compromised
key by removing it from `publisher.json` and distributed builds and running
`flare trust revoke FINGERPRINT`.

## Change the passphrase

```sh
.venv/bin/ignition-core key-password \
  --signing-key ~/.config/flare/signing/example-publisher/signing-key.pem
```

The command prompts for the existing passphrase and a confirmed replacement
(`>= 16` UTF-8 bytes), writes an encrypted owner-only temporary file beside the
key, flushes it to disk, and atomically replaces the key file. Key material,
fingerprint, profiles, builds, and signed cores remain unchanged. Wrong input
leaves the file untouched; interruption before replacement can leave a hidden
encrypted temporary file beside the key.

## Promote a development core

```sh
.venv/bin/ignition-core sign /data/flare-runtime/development \
  --output /data/flare-runtime/production \
  --signing-key ~/.config/flare/signing/example-publisher/signing-key.pem \
  --namespace example-publisher \
  --official-source https://huggingface.co/example-publisher/REPOSITORY
```

Signing never uploads files and never overwrites an existing destination. Key,
namespace, and official source may come from `[publishing]` in the
[configuration file](cli-design.md#signing-and-local-development) (explicit
flags win), locating `development-publisher.json` beside the config or via
`--development-publisher PATH` (exactly one profile; no development private key
is needed).

Signing verifies source signatures and stored payloads, then signs deployments
and ranks under the production identity with a fresh core ID—preserving weight
bytes, recorded licenses, and prepared execution contracts while keeping weight
identities independent of executables. Executable resources are authenticated
against their signed `chunk_sha256` commitments and verified for single-frame
zstd decodability and `decoded_nbytes`, while preserving compressed executable
companions verbatim without recompression (keeping executable `PayloadId`s
unchanged). Output uses directory canonical form (use `convert --form packed`
for a single-file core); logical-resource containers are rejected and require
re-export. Invalid cores fail before publication.

No checkpoint reload, compilation, graph capture, or GPU access is needed.
Signing hashes every unique source payload once across up to eight concurrent
workers (hard-linking deterministic wrappers on the same filesystem, or
stream-copying and hashing in one pass otherwise), reports three stderr progress
rows (`Verify source core`, `Install and verify payloads`, and `Publish core`),
and leaves the source core intact.
Multi-deployment signed cores are produced directly by
`ignition export --tp N[,N...]` (or recipe-declared multi-variant export) with
canonical LCM weight sharing ([Ignition CLI flags](cli-design.md#31-ignition-command-line-flags));
`ignition relocate-weights` rewrites unsigned `flare.locations` keylessly
([signing and local development](cli-design.md#signing-and-local-development)),
and `convert` performs key-free form conversion
([core snapshots](cli-design.md#core-snapshots)). Rebuild or restamp Flare
after updating embedded public profiles.
