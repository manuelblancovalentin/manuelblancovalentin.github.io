---
title: "Changelog"
nav_order: 23
permalink: "/nodus/docs/0.2.0a3/changelog/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/CHANGELOG.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

## 0.2.0a3

Correctness, packaging and deployment fixes for installing nodus for every user of a server. No new
scheduling features. The store and job formats are unchanged (schema 1): 0.2.0a2 and 0.2.0a3 can
share a store, and rolling back to 0.2.0a2 needs no restore.

### Fixes

- **Panel: closing could act on a store it no longer showed.** Its two refresh timers could fire
  while the screen was being torn down: a refresh then failed on a widget already removed, and,
  worse, a confirmation answered as the panel closed could still cancel a job. The panel now stops
  its timers before it closes, and every refresh, handler and dialog callback does nothing once
  closing has begun. No exception is silenced: a widget missing while the panel runs is still an
  error.
- **Tier A: a job that failed to start left a failed unit behind**, and `systemctl --user` reported
  the user manager `degraded` until `reset-failed`. Job units and wake-up timers are now unloaded
  when they end (`--collect`).
- **Panel: a flow's task count included jobs that only depend on it** (`sweep (7 tasks)` for 6),
  and detail labels ran into their values (`succeeded7`).
- **`adopt --scan` suggested an option that no longer exists** (`--success-if`). It now suggests
  `--completion-file`.
- **`nodus resource` now says that its counts cover the caller's own jobs**: resources belong to
  each user's store and are not shared between users.

### Running the right code

- **The `nodus` command now runs isolated from the caller's Python settings** (`python -I`): a
  `PYTHONPATH` holding another nodus (an old checkout, the legacy 0.1.x) or another `rich` or
  `textual` can no longer replace the installed code. Before, only launchers that ignore the
  environment protected it (pipx usually writes one; pip and uv do not).
  Jobs still get the caller's whole environment, `PYTHONPATH` included. A `pip install --user`
  copy keeps working.
- **A version never starts a job written with a newer job schema.** The job waits, with a reason,
  for a version that understands it. This makes future format changes safe while several versions
  share a store ([compatibility.md](/nodus/docs/0.2.0a3/compatibility/#several-versions-sharing-one-store)).
- **`rerun` warns when the active software environment differs from the submission's**
  (`VIRTUAL_ENV`, `CONDA_PREFIX`, environment modules' `LOADEDMODULES`): a rerun runs in the shell
  of whoever asks, and could otherwise succeed with other tools. `LOADEDMODULES` is now recorded at
  submission, with the other allow-listed variables.

### Packaging and deployment

- **The wheel includes the tldr page and the agent skills**, next to the man page
  (`share/nodus/tldr/`, `share/nodus/skills/`). `nodus paths` prints where an installation put
  them, and its interpreter, package and store.
- **A fifth agent skill, `nodus-observe`**, for watching processes nodus did not start; the
  `nodus-jobs` skill is shorter and says how to work on a shared server.
- **Dependency locks.** Each release from this one attaches `pylock.nodus-<version>-py3NN.toml`,
  one per supported Python: nodus and every dependency as one wheel with its SHA-256 hash, made
  from what PyPI serves, checked against PyPI, installed with pipx 1.20 in the release workflow,
  and attested.
- **Three documented installation profiles**: personal pipx, one global pipx installation, and
  managed servers with versions side by side, installed from the lock, pinned, and made the
  default by an atomic link switch ([deploy.md](/nodus/docs/0.2.0a3/deploy/)), each with its upgrade and
  rollback. `tools/install_system_wide.sh` is removed: pipx covers what it did and also locks the
  dependencies.

### Documentation

- **Linger**: on systemd machines only linger keeps jobs running after logout;
  `KillUserProcesses=no` does not. Users can usually enable it themselves (`loginctl
  enable-linger`). `doctor`, the quick start, install and troubleshooting guides now say so.
- **Several versions sharing one store**: what is guaranteed for running and waiting jobs,
  observations, notifications and rollback ([compatibility.md](/nodus/docs/0.2.0a3/compatibility/)).
- Shell progress lines use `"${NODUS_PROGRESS:-/dev/null}"`, harmless outside nodus. The design
  notes' flow-state rules now match the code (a dependency-failed task fails the flow). A
  cancelled job's wake-up timer is documented as harmless.

## 0.2.0a2

The first public alpha of the rewrite.

### Passive observation: kept apart from execution (changes `adopt` from 0.2.0a1)

- **No execution links.** Observed jobs can no longer be dependencies. `--after`, `--when`, flow
  files and Python conditions refuse them, and so does the store whatever the caller.
- **Removed adopt options.** `adopt` no longer takes `--after`, `--after-any`, `--after-start`,
  `--when` or `--slots`. It claims no slots or resources.
- **Registration starts nothing.** Registering never runs an admission tick, and the watcher no
  longer ticks when the observation ends. `priority` refuses observed jobs.
- **`--success-if` removed.** A check run by nodus is not evidence from the owning system. Use a
  completion record.
- **A vanished process only ends the observation** (`unknown`, termination `observation_ended`).
  Completion records understand more statuses:
  - checkpoint stops (`checkpoint`, `preempted`, `capped`…: `unknown`, termination `checkpoint`);
  - pending retries (`retry`, `requeued`…).

  A status word wins over an exit code. An `attempt_id` mapping ties a record to one attempt. A
  record that lands after the process ended still settles the job.
- **Logical jobs:** `--external-id` and `--external-attempt` take the project's own ids. A later
  PID with the same external id becomes the next attempt, and a duplicate attempt id is refused.
- **New commands:** `nodus observations` lists observed jobs, and `show` separates ancestry,
  logical grouping and dependencies (always none). Python: `nodus.observations()`,
  `Job.observation`, `nodus.unobserve()`.
- **Accounting:**
  - an observed process's CPU is its own time, summed over the processes seen;
  - a child with its own observation is excluded from its parent's total;
  - accounting is marked `partial`, or `unavailable` (not zero) when it could not be sampled.
- **`nodus blinded` / `nodus.blinded_view()`:** an allowlist view (opaque ids, neutral liveness,
  timestamps, numeric progress, resource use). It reads an allowlist of files and changes nothing.
  Every job now gets an opaque public id (`public.json`).
- **Local notifications** (`nodus notify`): opt-in per store, durable ids derived from the fact,
  exclusive-create deduplication, explicit acknowledgement, neutral events for blinded projects.
  Nothing is sent anywhere.

### Shared machines

- **A store's index can't be taken over by another user.** With the store on a network filesystem,
  the index lives in `/var/tmp/nodus-<uid>/`. nodus now creates that directory private and
  refuses to use it unless it is a real directory, owned by the user, that nobody else can write.
  Before, another user who created it first could have swapped the lock file or index for
  symlinks. `NODUS_INDEX_DIR` names a private local directory instead.
- A new store directory is created private (mode 0700). Existing stores keep their permissions.

### Project and release infrastructure

- **Releases:** `.github/workflows/release.yml`, with PyPI Trusted Publishing.
  - A manual TestPyPI rehearsal from `main` builds and checks the candidate once.
  - A `v*` tag promotes those exact files to PyPI, after approval, and creates a draft GitHub
    release.
  - `tools/release_check.py` validates versions, history, hashes and the index state. It refuses
    reusing a version.
  - Runbook: `docs/maintainers/releasing.md`.
- **Citation:** `CITATION.cff`, the single metadata source for Zenodo.
- **Community files:** `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue forms and a pull
  request template.
- **Documentation:**
  - new pages: overview, quick start (executed by the tests), states and recovery, observation,
    notifications, examples, comparison, troubleshooting, compatibility policy, citation;
  - generated CLI and Python references (`tools/gen_reference.py`);
  - a versioned website bundle (`tools/export_docs.py`, see `docs/site/HANDOFF.md`).
- CI pins its actions to commit SHAs, with read-only permissions.

### Packaging and installation

- The version is set only in `nodus/__init__.py`. The packaging reads it from there, and a test
  checks that the man page, README and changelog agree with it.
- **Linux only, enforced.** On another system every command and the Python API refuse with
  `UnsupportedPlatformError` before any store is created or changed. `--version`, `--help` and
  `doctor` still work and explain the requirements.
- **Store compatibility.** New stores record the version that created them. A store written with a
  newer schema is refused (`StoreVersionError`) and left unchanged, never misread.
- `nodus doctor` adds:
  - this installation's package and interpreter;
  - every `nodus` on PATH, with a warning when the first one is another installation;
  - legacy 0.1.x data in `~/.nodus`, reported and never touched;
  - the store schema and who created it;
  - active jobs, with a warning against upgrading in place.
- Metadata changes:
  - a new description;
  - classifiers for Python 3.10–3.14;
  - Documentation, Changelog and Source URLs;
  - `py.typed`;
  - absolute links in the README, so they work on PyPI;
  - an sdist without caches, agent settings or README images (203 KB instead of 2.1 MB).

  The `tui` extra is kept for old instructions.
- `docs/install.md`:
  - requirements;
  - pipx, uv tool or pip;
  - jobs keep the submitter's environment and interpreter;
  - durable install locations;
  - no in-place upgrades with active or waiting jobs;
  - store backup, compatibility checks and rollback;
  - telling this nodus from legacy 0.1.x, and preserving its data.
- `tools/check_dist.py` (Linux):
  - builds the wheel and sdist, runs `twine check --strict`, inspects their files and metadata,
    and prints SHA-256;
  - installs each artifact alone into empty environments, per Python version, and checks the CLI,
    doctor, help, man page, jobs, a flow, rerun accounting, the panel and the API on each tier;
  - checks pipx and uv tool installs, and that jobs inherit the submitter's environment;
  - optionally checks legacy and earlier-0.2 upgrades and rollbacks.

## 0.2.0a1 (never published; its changes are listed here with 0.2.0a2's)

### Added

- **Observing processes nodus did not start** (`nodus adopt PID`, `nodus.adopt()`).
  - Strictly observational. nodus never signals, cancels, restarts, renices, reparents or limits
    the process or its descendants. `cancel` refuses it from every caller (bulk, project-wide,
    the panel, Python), `rerun` refuses it, and `unobserve` only stops watching. It takes no slots
    (`--slots N` to count it) and no resources.
  - Identity is host, boot id, PID and start time.
  - The outcome comes only from explicit evidence (`--completion-file` with an optional
    `--completion-map`; `--success-if` was removed later). Disappearing gives `unknown`, never success. So do a
    reboot and an end that nobody watched.
  - Progress comes from its log (`--progress-from tqdm`, `--progress-regex`) or from files it
    already writes (`--progress-file`: a JSON snapshot or JSONL events, with `--progress-map`).
  - `--job JOB` adds a resumed run (a new PID) as the next attempt, or watches again after the
    watcher stopped.
  - `adopt --scan` lists candidates; `--dry-run` shows what would be recorded.
- **Inherited start ETA:** a waiting job whose dependencies are running with progress shows when it
  can start (panel `~12m`, `show` `expected`).
- Read-only and progress-only modes refuse writing progress records (CLI, `progress()`, `steps()`,
  `track()`). The docs say what progress-only does not hide: commands, names, states, exit codes
  and evidence.

- **Jobs can be referred to by name everywhere an id is accepted:** conditions, `--after`, flow
  files and every command.
  - Forms: `prep`, `project::prep`, `project::scope::prep`, `flow/task`, `project::flow/task`.
  - Names are bound at submit time, with hints on typos.
  - Flow tasks can depend on jobs outside their flow.
- **Scopes** (`--scope`, `Scope(...)`): nested namespaces inside a project.
- **Progress and milestones.** Every attempt gets `$NODUS_PROGRESS`; jobs append `0.42`, `3/10`,
  `train 3/10` or JSON lines (`step`, `done`, `total`, `progress`, `message`, `weight`, `steps`).
  A job without named milestones has one implicit milestone; moving to the next closes the
  current; overall progress is the weighted mean. Helpers: `nodus progress` (also `--job JOB`),
  `nodus.progress()`, `nodus.steps()`, `nodus.track()`. Flows aggregate their tasks. The panel
  shows a coloured bar and ETA per row and a bar per milestone in the details; `ls` gains a
  `PROGRESS` column and `show` the milestones. Jobs also get `$NODUS_JOB` and `$NODUS_ATTEMPT`.
- **References are paths.** `sweep/prep` (relative: from the current scope outwards),
  `@vision/sweep/prep` (absolute), `flow/task`, and `flow/task:0` or `flow/task:lr=0.1` for one run
  of a matrix task, on the command line, in conditions, in flows and in Python. Scopes are
  `/`-separated (`--scope sweep/lr`). Ambiguous paths are refused. `nodus show` prints a job's
  path, `Job.ref` returns it. The 0.2.0a0 form `project::scope::name` is still read. Project names
  can't contain `/`, `:` or `@`.
- **Named resources and time windows.** `nodus resource add NAME CAPACITY [--devices IDS --env VAR]
  [--window SPEC]... [--on-close warn|stop]`; jobs ask with `--needs NAME[=N]` (flows: `needs`).
  Admission respects capacity in priority order; devices are allocated exclusively and passed in the
  named variable and `NODUS_RESOURCE_<NAME>`; jobs wait for closed windows and start when they open;
  `--within-window` requires the time limit to fit; closing windows warn or stop running jobs (exit
  code 122). Python: `add_resource()`, `remove_resource()`, `resources()`, `submit(needs=,
  within_window=)`, `Job.alloc`.
- Scheduled ticks are deduplicated, and never recreate a store that was deleted.
- **Slot pools and priorities.** `nodus slots N [-p PROJECT]` caps how many jobs run at once,
  store-wide or per project; `-P/--priority N` orders admission (higher first, then oldest);
  `--slots N` weights a job; `nodus priority N JOB...` changes it while the job waits. No
  starvation (lower priorities can't overtake a blocked job in its pool) and no preemption. Ready
  jobs held back show as `queued`, with the reason in `show`, `ls`, `tree` and the panel. Python:
  `nodus.set_slots()`, `nodus.slots()`, `submit(priority=, slots=)`, `Job.set_priority()`,
  `Job.queue`.
- **The monitor panel**, `nodus watch` (or bare `nodus` in a terminal), modelled on the 0.1
  dashboard: a tree of projects, scopes, flows and jobs with live CPU%, memory and runtime; details
  with condition evaluation; live numbered logs; process tree; dependency graph. Cancel, rerun,
  archive, filter, fold and change priorities from the keyboard. Part of every install (Textual is
  a dependency). For a flow, the processes tab shows all its running tasks.
- `nodus archive JOB...` (and `--undo`): hide finished jobs from `ls` and the panel without deleting
  anything; `ls --archived` shows them.
- `python -m nodus`.
- A man page (`man nodus`, installed with the wheel), a tldr page, and agent skills (`skills/`) for
  running jobs, building flows, the Python API and diagnosing failures.
- Evidence now says when leftover processes were killed after the job exited.
- README demos (GIFs) recorded from a real shell and the real panel by `docs/demo/record.py`.
- **Python API:**
  - `JobManager`, `Project` and `Scope` context managers that carry defaults;
  - `Job` handles, which are their id as an int;
  - conditions built with `&`, `|`, `^` and `~`, plus `nodus.after()` and `nodus.before()`;
  - `nodus.flow()` from a dict;
  - `nodus.job()` and `nodus.jobs()` lookups.

### Changed (after an independent review of 14fcb90)

- **Reruns go through admission.** A rerun used to start at once, ignoring slot limits, flow
  `max_parallel`, resource capacity and the job's condition. It is now a request that waits
  (`waiting`) and is admitted like a new job; `cancel` withdraws it. Its condition is checked:
  if it can no longer hold (`dependency_failed`, `skipped`), the rerun is refused unless
  `--ignore-condition` (recorded). `api.rerun` returns the job's status, `Job.rerun()` its state.
- **`unknown` jobs cannot be rerun** until resolved (`nodus resolve`), so the work never runs twice.
- **Flow state:** a task that is `dependency_failed` (it could not run because a required job failed)
  now makes the flow `failed`, and a task cancelled on its own makes it `cancelled`; before, both
  counted as success. `states.flow_state` holds the full table.
- **Accounting keeps every attempt:** `nodus stats` reports cumulative and latest-attempt CPU and
  wall hours, attempts per group, and `--by flow`; `show` lists each attempt's usage and the total.
  `cpu_hours`/`wall_hours` in `stats --json` are now cumulative (`*_latest` for the old meaning).
- **Rerun provenance:** reruns record who asked, from where, and how the environment differs from the
  submission; each attempt records which environment it ran with (`intent.json`: `origin`,
  `env_source`).

### Added

- **`--read-only`, `--no-logs`, `--progress-only`** (and `NODUS_READ_ONLY`, `NODUS_NO_LOGS`,
  `NODUS_PROGRESS_ONLY`): inspection that cannot affect execution, and blinded monitoring that never
  opens job output.

### Fixed

- **Install instructions:** `pip install nodus` installs the legacy 0.1.1 from PyPI. The README now
  says so and installs from GitHub pinned to a commit (`pip install "nodus @ git+...@<COMMIT>"`).
- Cancelling a job in its first instant now gives `cancelled` immediately. It used to show
  `starting`, then `failed_to_start` after 30 s.
- Times in stored conditions are written as `@epoch`, so dates before 2001 round-trip.

## 0.2.0a0

A complete rewrite. Incompatible with 0.1.x, which remains available under the git tag
`legacy-0.1.1`.

### Added

- **Per-job supervisor (shim).**
  - Child subreaper; runs the job in its own session.
  - Atomic `shim.json` and `exit.json` records.
  - Signal forwarding with a grace period, then SIGKILL of the whole tree.
  - Time limits.
  - Leftover processes are killed when the job's main process exits (`--allow-daemons` to keep them).
- **Two isolation tiers.**
  - Tier A, `systemd-run --user` units: cgroup containment, exact CPU and memory accounting, jobs
    survive their supervisor.
  - Tier B, detached supervisor, for systems without a user manager.
- **Evidence-based states:** `running_unsupervised`, `lost`, `unknown`, `failed_to_start`, etc.
  Every state carries the evidence behind it.
- **Launch conditions:**
  - `ok()`, `failed()`, `done()`, `started()`, `after()` and `before()`;
  - combined with `&&`, `||`, `^`, `!` and parentheses, using three-valued evaluation;
  - `--after`, `--after-any` and `--after-fail` shorthands;
  - failure propagation as `dependency_failed`, and `skipped` for branches not taken.
- **Flows**, read from stdin in TOML or JSON:
  - matrix expansion, defaults, `max_parallel`;
  - validation: cycles, unknown or duplicate names, unknown fields;
  - one id for the whole graph.
- **CLI:** `submit`, `run`, `ls`, `show`, `tree`, `logs`, `wait`, `cancel`, `rerun`, `resolve`,
  `stats`, `doctor`, `tick`, `reindex`. Exit codes are fixed for every terminal state.
- **Provenance:** command, cwd, executable, git commit, branch and dirty-diff hash, an allow-listed
  environment, host and user.
- **Secrets:** the environment is passed through a 0600 file that is deleted when the job starts.
- **Storage:** files are the source of truth, with a rebuildable SQLite (WAL) index. On network
  filesystems the index moves to local disk automatically.
- **Python API:** `nodus.submit`, `submit_flow`, `wait`, `cancel` and `status`. `import nodus` is
  side-effect free.
- **License:** MIT. Releases 0.0.x to 0.1.1 shipped an empty LICENSE file.
