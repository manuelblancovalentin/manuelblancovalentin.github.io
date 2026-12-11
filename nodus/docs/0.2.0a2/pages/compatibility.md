---
title: "Versions and compatibility"
nav_order: 20
permalink: "/nodus/docs/0.2.0a2/compatibility/"
nodus_version: "0.2.0a2"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a2/docs/compatibility.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

## Version numbers

nodus uses [PEP 440](https://peps.python.org/pep-0440/) versions of the form `X.Y.Z`, with
pre-releases `X.Y.ZaN` (alpha), `bN` (beta) and `rcN` (release candidate).

- The version is set in one place only: `__version__` in `src/nodus/__init__.py`. The packaging
  reads it from there, and the release check (`tools/release_check.py source`) refuses a release
  unless the man page, the README status line, `CHANGELOG.md` and `CITATION.cff` all agree with
  it, and the tag is `v` plus the version.
- **A version number is used once.** A version that reached PyPI or TestPyPI is never replaced,
  even if it is deleted there; a fix gets a new number. (0.2.0a1 was never published, and its
  changes are part of 0.2.0a2.)
- Legacy 0.1.x is an unrelated earlier program under the same name. Nothing in 0.2 reads its
  data, and no 0.2 version is compatible with it.

## What compatibility means, by phase

| Phase | Versions | Promise |
|---|---|---|
| Alpha | `0.2.0aN` | Anything may change between alphas: commands, options, Python API, store format. Every change is listed in the changelog, breaking ones first. A store written by a newer schema is refused, never misread. |
| Beta | `0.2.0bN` | The CLI, the Python API and the store format are frozen, except to fix defects; such a fix is marked **breaking** in the changelog. |
| RC and 0.2.x | `0.2.0rcN`, `0.2.x` | No breaking changes. Deprecations warn for at least one minor release before removal. |
| 1.0 onward | `X.Y.Z` | [Semantic Versioning](https://semver.org): breaking changes only in a new major version. |

**What counts as public interface:**
- command names, options, exit codes and `--json` output keys;
- the Python names exported by `nodus` (`nodus.__all__`), and their documented parameters, except
  the methods of `nodus.Store`, which is low level;
- the store layout and its `schema` number;
- the environment variables jobs receive (`NODUS_PROGRESS` and others);
- the progress record format.

The human-readable output of `ls`, `show` and the panel is not public interface: don't parse it,
use `--json`.

## The store

The store (`~/.local/state/nodus` or `$NODUS_HOME`) records a schema number in `store.json`.

- A nodus that reads a newer schema refuses the store and changes nothing (`StoreVersionError`).
- A new schema comes with an automatic migration of older stores. The migration is tested, and
  the changelog says how to roll back (restore the backup taken before upgrading; see
  [install.md](/nodus/docs/0.2.0a2/install/)).
- New files added within the same schema (such as `public.json`, added in 0.2.0a2) are written
  for older jobs on first use, and are never required.

## The changelog

`CHANGELOG.md` has one section per version, newest first.

- Unreleased work goes in a section headed `## X.Y.Z (unreleased)`.
- The release commit removes `(unreleased)`. The release check refuses a release whose section
  is missing, empty or still unreleased.
- Each entry says what changed for users, and why if it is not obvious. Breaking changes are
  marked as such and say what to do instead.
- Released sections are not rewritten, except to fix errors in them.
