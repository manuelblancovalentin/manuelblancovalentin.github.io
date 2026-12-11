---
title: "Versions and compatibility"
nav_order: 21
permalink: "/nodus/docs/0.2.0a3/compatibility/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/docs/compatibility.md"]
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
  [install.md](/nodus/docs/0.2.0a3/install/)). A migrated store is refused by older versions, including the
  admission passes of their still-running jobs (see below).
- New files added within the same schema (such as `public.json`, added in 0.2.0a2) are written
  for older jobs on first use, and are never required.

## Several versions sharing one store

Upgrading while work exists means two installations act on one store at the same time. A job's
supervisor and an observation's watcher keep running from the installation that started them,
while the user's `nodus` command is already the new one. Keeping the old executable installed is
necessary, but it isn't enough: queued jobs, admission passes and records are shared. This is the
contract, and what each part rests on.

| What | Who acts on it after an upgrade | Promise |
|---|---|---|
| **A running job** | Its supervisor, from the installation that started it. The supervisor's code is loaded when the job starts and needs only the standard library. | It runs to the end and records its outcome, even if that installation's files are replaced. (Tested: an in-place reinstall under running jobs on both tiers recorded exit 3 as `failed` and a clean exit as `succeeded`.) It is not migrated to the new version. |
| **The admission pass at a job's end** | That same supervisor starts an admission pass with **its own installation's** interpreter and package (`python -I`, with the package path fixed when the job started). | It works as long as that installation exists. If it was removed, waiting jobs start at the next `nodus` command of any version instead. |
| **A waiting (queued) job** | Whichever version runs the next admission pass: any `nodus` command, the panel, or a supervisor whose job just ended. | **Any installed version may start it, whichever version submitted it.** (Tested: a job queued by the new CLI was started by the old installation, through its supervisor's admission pass.) Every job records the schema of the nodus that submitted it (0.2.0a2 already did). From 0.2.0a3, a version never starts or rules out a job with a newer job schema: the job waits, with a reason, for a version that understands it. A release raises the schema when its jobs carry anything an older admission pass would mishandle. 0.2.0a2 predates this check, so it would start such a job; no release has raised the schema yet (0.2.0a2 and 0.2.0a3 both write schema 1), and a release that does will say so and require 0.2.0a2 to be retired first. |
| **An observation** | Its watcher, from the installation that adopted the process. It is passive: it reads `/proc` and writes the observation's records. | It continues until the process ends or `unobserve`, whatever installation is current. Any version reads and settles its outcome. |
| **Notifications** | Events are recorded by whichever version refreshes the job; acknowledgements by whichever version runs `notify ack`. | Shared. Each version sees the other's events and acknowledgements. (Tested in both directions.) |
| **The store format** (`store.json`, `schema`) | Every version checks it on open. | Within one schema, versions only add files and fields, and older versions ignore them. A version refuses a store with a newer schema and changes nothing. A schema change is announced in the changelog. Since it locks older versions out of the store (including the admission passes of their running jobs), upgrade to such a release only once no older version has work in the store, as in [Upgrading](/nodus/docs/0.2.0a3/install/#upgrading). |
| **The index** (`index.sqlite`) | Every version. | It is a cache of the files. Changes within a schema only add columns, which older versions ignore. `nodus reindex` (any version) rebuilds it. (Tested: old and new reindex the same store to the same jobs.) |
| **Rollback** | | **Within the same schema:** point the command back to the older version. Jobs started by the newer one keep running under it, so keep it installed until they end. Waiting jobs that the newer version wrote with a newer job schema stay waiting until it runs again; cancel or resubmit them with the older version. **Across a schema change:** restore the backup taken before the upgrade ([Rolling back](/nodus/docs/0.2.0a3/install/#rolling-back)). |

What this means in practice:
- Keep every installation that still has running jobs, waiting jobs' supervisors or watchers.
  `pgrep -af <installation>/bin/python` lists them, as does the side-by-side layout's `status`.
- An upgrade within a schema is safe with work in progress. The new command can be used at
  once, and old supervisors finish their jobs.
- Before an upgrade that changes the schema, let each user's work finish (`nodus doctor` lists
  active jobs), and back up the store.

## The changelog

`CHANGELOG.md` has one section per version, newest first.

- Unreleased work goes in a section headed `## X.Y.Z (unreleased)`.
- The release commit removes `(unreleased)`. The release check refuses a release whose section
  is missing, empty or still unreleased.
- Each entry says what changed for users, and why if it is not obvious. Breaking changes are
  marked as such and say what to do instead.
- Released sections are not rewritten, except to fix errors in them.
