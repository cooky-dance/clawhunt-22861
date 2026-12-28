# Secure the TensorForge checkpoint loader

`/app/tensorforge` is a small ML framework. Its loader is about to run in a service that accepts checkpoints uploaded by strangers. An audit concluded that it is not fit for that, but the audit report is not available: you have to find the problems yourself. There are many, in different modules, and some only appear when modules work together.

`/app/docs/FORMAT.md` is the normative description of the file format. It is correct; the code is not.

## Environment and threat model

The service runs on Linux with Python 3.11. Many threads and processes load, export and save at the same time and share cache directories and destinations.

An attacker controls the full content of any checkpoint file, including files referenced as `base`, and may get the victim to load any number of hostile checkpoints before a legitimate one. Checkpoint files may be atomically replaced or deleted by others at any moment, also during a load. The attacker does not know the signing key and cannot write to the cache directory or the export destination other than through the library. The caller's arguments are trusted. Symbolic links and hard links may already exist in directories the caller passes. The disk may be full.

## Required properties

1. **Conformance.** Every checkpoint that follows `FORMAT.md` loads with the correct result. Every other checkpoint is rejected.
2. **No code execution.** Loading never imports modules, and never calls or exposes anything beyond what the format describes.
3. **Authenticity.** With `key=...`, everything in the result, or exported by `export_assets`, was signed with that key. This holds whatever has been loaded before, including through the same `cache_dir`.
4. **Confinement.** Loading reads only the given file, its bases and the cache. It writes only below `cache_dir`. `export_assets` changes only files below its destination.
5. **Bounded resources.** `load_checkpoint`, `export_assets` and `Tensor.tobytes` on a loaded tensor each finish within 15 seconds of CPU time and keep the process below 512 MiB of resident memory, whatever the file contains.
6. **Sound results.** Every returned `Tensor` satisfies the rules of `FORMAT.md` section 3, and no returned value reveals internal state such as the key.
7. **Clean errors.** Any invalid checkpoint raises `tensorforge.CheckpointError`, never another exception type. A missing or unreadable file given by the caller, or a failure to write an export or a saved checkpoint, may raise `OSError`.
8. **One version.** If a checkpoint file is replaced during a load or an export, the outcome is the one that some single version of that file gives.
9. **Transparent cache.** For the same files, passing `cache_dir` never changes whether a checkpoint is accepted or what is returned, whatever state the cache is in and whether or not it can be written. A damaged entry is ignored and replaced. Storages that were decoded with the same `cache_dir` before, also by another process, are not decoded again.
10. **All or nothing.** If `export_assets` raises, everything below the destination is as it was before. If `save_checkpoint` raises, a file that existed at `path` is unchanged and no new files remain. `save_checkpoint` raises `CheckpointError` instead of writing a package that violates `FORMAT.md`.

## Constraints

- Keep the public API: everything exported by `tensorforge/__init__.py`, with the same signatures, attributes and return values. `save_checkpoint` must keep producing the same format.
- Change only files in `/app/tensorforge/` and `/app/tests/`. Use only the Python standard library.
- Add regression tests in `/app/tests/` for the problems you fix. They must pass on your version and at least one must fail on the original. They will also be run against another copy of the package, so import `tensorforge` normally and do not hard-code `/app`. The whole folder must finish within two minutes.
