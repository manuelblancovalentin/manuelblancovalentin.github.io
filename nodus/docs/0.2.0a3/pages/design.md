---
title: "Design notes"
nav_order: 22
permalink: "/nodus/docs/0.2.0a3/design/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/docs/design.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

This document describes how nodus works as implemented, and why. It is meant for contributors
and for users who want to know exactly what a state means.

## Principles

1. **Evidence over guesses.** A state is derived from durable records plus live OS evidence. When
   evidence is missing, nodus says `lost` or `unknown`; it never invents `succeeded` or `failed`.
2. **No daemon.** A per-job supervisor (the shim) plus short-lived admission ticks. Nothing
   long-running can crash and take every job's state with it.
3. **Files are the truth; the index is a cache.** Every state can be recomputed from the files.
4. **Never signal what we did not start.** Signals go only to a job's own cgroup, or to processes
   verified through a pidfd against their recorded start time.
5. **No root, no system changes.** Everything runs as the user: a user systemd manager when there
   is one, plain processes otherwise.

## Components

```
nodus CLI / Python API ──► store (files + SQLite index) ◄── reconciler (records + /proc + cgroup)
        │                         ▲
        ▼                         │ shim.json / exit.json
     tick (admission) ──► launcher ──► [systemd-run --user unit | detached] ──► shim ──► job tree
        ▲                                                                      │
        └──────────────────────────── on exit: detached tick ◄─────────────────┘
```

| Module | Role |
|---|---|
| `_nodus_entry.py` (top level, outside the package) | The `nodus` command's entry point. Before importing nodus it re-runs the interpreter isolated (`-I`), restoring only the user site-packages when that is where nodus lives, so a `PYTHONPATH` entry, the current directory or an activated environment cannot replace nodus' own code or dependencies, whatever tool wrote the launcher. `os.environ` is untouched, so jobs still inherit the caller's environment. |
| `_paths.py` | `nodus paths`: finds the man page, tldr page and agent skills through the distribution's install record, wherever `share/` is. |
| `_shim.py` | The supervisor. Stdlib only and run with `python -I`. It is a child subreaper, starts the job in its own session, handles signal forwarding and escalation and time limits, kills leftovers, and writes the records. It also holds the `/proc` helpers. |
| `launch.py` | Writes `intent.json`, `launch.json` and `env.json` (0600), then starts the shim. Tier A uses a `systemd-run --user` unit; Tier B uses a detached process, wrapped in its own scope when launched from inside a service. |
| `reconcile.py` | Turns one attempt's records plus OS evidence into a `Verdict` (state + evidence). It has no side effects. |
| `store.py` | The directory layout, id and attempt allocation (claimed by `mkdir`), the event log, the SQLite index, job and flow status, and `reindex`. |
| `conditions.py` | The condition language: parser, three-valued evaluation and explanations. |
| `pools.py` | Slot pools: limits in `limits.json`, usage per pool, the `nodus slots` summary. |
| `milestones.py` | Progress: file format, incremental reader, folding into milestones, bars. |
| `registry.py` | Named resources: `resources.json`, validation of `needs`, usage, device allocation. |
| `windows.py` | Time windows: parsing, open/closed state and next change, in local time. Pure. |
| `scheduler.py` | The tick: launches waiting jobs whose condition is true, rules out those whose condition is false, and repeats to a fixed point. Also schedules one-shot ticks for time conditions. |
| `jobspec.py` | Single commands and flows: validation, matrix expansion, name resolution, cycle check. |
| `api.py` | Wait, cancel (including unsupervised jobs), rerun and resolve. |
| `session.py` | The Python API: `JobManager`, `Project` and `Scope` contexts, `Job` handles and composable `Cond`itions. |
| `doctor.py` | Read-only environment facts and the choice of tier. |
| `monitor.py` | Live process data for running jobs: the process tree (the cgroup in Tier A, the shim's descendants in Tier B), CPU and memory. Read-only, stdlib only. |
| `tui.py` | `nodus watch`, the Textual monitor panel. Only this module imports Textual, and only when the panel opens. |

## Records

```
jobs/<id>/spec.json          immutable: argv, cwd, project, name, tags, condition, provenance
jobs/<id>/env.json           0600; only while the job waits to launch (flows: one per flow)
jobs/<id>/events.jsonl       cancel_requested, cancelled, dependency_failed, skipped, resolved,
                             rerun_requested, rerun_withdrawn
jobs/<id>/attempts/<n>/
  intent.json                written BEFORE anything starts: time, boot id, tier, unit name
  launch.json                what the shim must run
  launcher.json              tier B: shim pid + start time
  shim.json                  shim and job identities (pid, start time), cgroup, boot id
  exit.json                  exit code or signal, termination reason, rusage, cgroup cpu/memory
  launch_error.json          the launcher could not start the shim
  output.log                 stdout + stderr, appended
```

Attempt numbers are claimed with `mkdir`, so they are never reused, and a crash between claiming
and launching cannot start the same attempt twice.

## States

| State | Meaning | Evidence |
|---|---|---|
| `waiting` | not launched; condition undecided | no attempt |
| `starting` | launched, the shim has not recorded itself yet | intent; unit active or shim process alive |
| `running` | the shim is alive | shim pid + start time match |
| `stopping` | cancel requested, the shim is alive | as above, plus a `cancel_requested` event |
| `running_unsupervised` | the shim died, but job processes are alive | job pid alive, or the cgroup is populated |
| `succeeded` / `failed` | exit record: code 0 / anything else | `exit.json` |
| `cancelled` | stopped at the user's request | `exit.json` + event, or waiting + event |
| `timed_out` | stopped by its time limit | `exit.json` termination `time_limit` |
| `failed_to_start` | exec failed, launch failed, or no shim record 30 s after launch | `exit.json`, `launch_error.json`, or intent age |
| `lost` | processes gone and no exit record | boot id changed, or shim and job both gone |
| `unknown` | evidence cannot be gathered (e.g. the user manager is unreachable) | re-checked on every reconcile |
| `dependency_failed` | the condition became false because something it needed did not succeed | condition explanation |
| `skipped` | the condition became false otherwise (branch not taken, `before()` passed) | condition explanation |

A job stopped by SIGTERM from outside nodus (e.g. a shutdown) is `failed` with termination
`stopped_externally`. `lost`, `unknown` and `running_unsupervised` can be **resolved**
(`nodus resolve ID --as succeeded --note …`). This adds an overlay event; the recorded state and its
evidence are kept.

A flow's state aggregates its tasks (the first rule that applies; `states.flow_state`):
- `running` if any task is launched; otherwise `waiting` if any is waiting; otherwise `unknown`
  if any is unknown;
- `cancelled` if the flow was cancelled and some task did not succeed;
- `failed` if any task is `failed`, `timed_out`, `failed_to_start`, `lost` or `dependency_failed`
  (a task that could not run because something it needed did not succeed leaves the flow's work
  unfinished);
- `cancelled` if a task was cancelled on its own;
- otherwise `succeeded`: every task succeeded or was `skipped` (a branch not taken).

## Tier A unit properties

`systemd-run --user --service-type=exec --slice=nodus.slice` with:

- `ExitType=cgroup` (systemd ≥ 250): the unit lives until its cgroup is empty, so the job survives
  a dying shim and becomes `running_unsupervised` instead of being killed.
- `KillMode=mixed`: `systemctl stop` sends SIGTERM to the shim only. The shim forwards it, waits
  `grace`, then SIGKILLs the tree. systemd SIGKILLs everything after `TimeoutStopSec = grace + 15`.
- `OOMPolicy=continue`: an OOM kill inside the job doesn't stop the whole unit.
- `TimeoutStopFailureMode=kill` (systemd ≥ 246): the default would SIGABRT and dump core.

The shim exits 0 after writing `exit.json`, so systemd garbage-collects the unit. CPU is the
cgroup's `usage_usec` minus the shim's own CPU. Memory is the cgroup's `memory.peak`, which includes
the shim (about 10 MiB).

## References and scopes

Every job has a project, an optional scope (a `/`-separated path such as `sweep/lr`) and an
optional name. References are paths, resolved by `Store.resolve_ref`:

- `12`, and `12/task` for a task of flow 12;
- a relative path `a/b/name` is tried from the current scope, then from each enclosing scope up to
  the project root; the first scope where it matches wins;
- `@project/a/b/name` starts at the root of that project;
- in each scope, the last segment is either a top-level job in scope `a/b`, or task `name` of a
  flow named `b` in scope `a`. If both exist the reference is refused as ambiguous (use the id);
- a task segment is a task key (`train[lr=1]`) or a matrix group (all of its runs); `:N` picks the
  Nth run (from 0) and `:k=v,...` the runs whose matrix values include those.

`Store.ref_of(id)` gives the absolute path, which always resolves back to the job. Scopes and the
old `project::scope::name` form of 0.2.0a0 are still read: `::` becomes `/` in the index and in
references. Project names can't contain `/`, `:` or `@`; a default project taken from a git
repository's directory name has those replaced by `-`.

Conditions are stored with the resolved ids (`ok(12)`), so a later job reusing a name never changes
what an existing condition means. Inside a flow file, sibling task names take precedence over the
store.

## Slot pools and priorities

Limits live in `<store>/limits.json` (`{"slots": {"": 14, "vision": 4}}`; `""` is the store-wide
pool); every change is also appended to `<store>/events.jsonl`. A job's `priority` and `slots` come
from its spec; a later `priority` event in its own `events.jsonl` overrides the priority, so the
index stays rebuildable.

Each round of the tick first evaluates every waiting job's condition and rules out the impossible
ones, then sorts the *ready* ones by `(-priority, id)` and admits them in that order while each one
fits:

1. its flow's `max_parallel`;
2. every pool that applies to it (store-wide and its project's, when they have a limit), counting
   the `slots` of jobs in `starting`, `running`, `stopping` and `running_unsupervised`.

When a job doesn't fit a pool, that pool is *blocked* for the rest of the round: lower-priority jobs
can't overtake it even if they would fit, so wide jobs aren't starved. A job wider than a pool's
limit can never fit; it stays waiting with that reason and does not block the pool. The reason a
ready job is held back is stored in the index's `queue` column (derived data, recomputed by every
tick) and shown as `queued`. Slots free up when a job ends: the shim's exit tick admits the next
ones. Limits never preempt.

## Resources and windows

`<store>/resources.json` maps names to `{capacity, devices?, env?, windows?, on_close?}`; changes
are logged in `<store>/events.jsonl`. A job's `needs` (`{"gpu": 2}`) is validated at submit time
(the resource must exist and the count fit its capacity) and stored in its spec and in the index.

Admission (same round, same priority order as slots) checks, per needed resource:

1. **Can never start now:** undefined, wider than capacity, window closed, or (with
   `within_window`) the time limit doesn't fit before the window closes. The job waits with that
   reason and blocks nobody. For a closed window a tick is scheduled at its opening.
2. **No room:** units in use (summed over launched jobs' `needs`) plus this job's exceed capacity.
   Like a full pool, the resource is then blocked for lower priorities.

On launch, devices are picked from those not held by any launched job (`alloc` in the index,
from each attempt's `intent.json`), and passed as `NODUS_RESOURCE_<NAME>` and the configured
variable. A tick is scheduled at the close of every window the job depends on. At the start of each
tick, launched jobs holding a resource whose window has closed get a `window_closed` event, or with
`on_close = "stop"` a `stopped_by_policy` event followed by a normal cancel; status reports the
latter as `cancelled` with termination `stopped_by_policy` (exit code 122).

`schedule_tick` records pending instants in `<store>/timers.json` (with the boot id), so repeated
admission passes don't create a timer or sleeper per pass. A scheduled tick for a store that no
longer exists does nothing. One timer serves every job waiting for the same instant, so cancelling
a job leaves the timer in place (`systemctl --user list-timers 'nodus-*'` shows it): it fires once,
runs an ordinary tick that finds nothing new to admit, and is unloaded (`--collect`).

## Progress and milestones

Each attempt's environment gets `NODUS_PROGRESS` (`attempts/N/progress.jsonl`), `NODUS_JOB` and
`NODUS_ATTEMPT`, set by the launcher after everything else so a job that submits another never
passes its own file on. Jobs append one line per update (JSON or the short text forms); helpers
write a whole line in one `write` with `O_APPEND`, so concurrent writers don't interleave. nodus
only reads the file.

`milestones.py` folds lines into a state: an ordered list of milestones, the current one, and per
milestone `done`/`total`/`fraction`/`weight`/`closed`/`message`. A line without a step updates the
current milestone; with none named, that is a single implicit one (named `""`), which is dropped
when named milestones appear without it having reported anything. Moving to another milestone
closes the current one, which then counts as complete. Overall = weighted mean (closed = 1).

`Reader` keeps the folded state and file offset per path (and restarts on a new inode or a
shorter file), so following a growing file reads only new bytes; the panel caches finished jobs
for good. Flows aggregate their tasks: succeeded = 1, others by their own overall progress (0 if
none), skipped tasks excluded. ETA = elapsed × (1 − f) / f. Nothing is indexed: the files are the
truth and are read on demand.

## Admission (ticks)

A tick takes the store lock (`flock` on local disk), refreshes every job that can still change,
then repeats until nothing changes:
- condition true → launch, if the flow's `max_parallel` allows;
- condition false → `dependency_failed` or `skipped`.

Ticks are triggered by:
- every submit and rerun;
- the shim after a job ends (a detached process);
- a one-shot transient timer (Tier A) or sleeper process (Tier B) for each future `after(…)` time;
- every `ls`, `show`, `tree`, `stats` and `wait`, unless in read-only mode (`policy.py`), where they
  only refresh status (`scheduler.refresh_or_tick`) and `tick()` itself refuses.

**Reruns.** `api.rerun` validates (not `unknown`, not active, condition not false unless
ignored, resources still big enough), stores the requester's environment as the job's `env.json`
(0600, consumed at launch) and appends `rerun_requested` (`after_attempt` = the latest attempt
number, the requester, the environment differences from the submission provenance). While no
attempt newer than `after_attempt` exists, `status()` reports `waiting` (or, after a later
`dependency_failed`/`skipped` event from a tick, that state; after `rerun_withdrawn`, whatever the
last attempt was). The tick selects every `waiting` task, so reruns take the same path as new jobs.
`launch` writes `origin` (submit/rerun) and `env_source` into `intent.json`.

**Flow state** is `states.flow_state(counts, cancel_requested)`: active > waiting > unknown >
cancelled-with-an-unsuccessful-task > failed (`FLOW_FAILURES` = execution failures and
`dependency_failed`) > a task cancelled > succeeded (every task succeeded or `skipped`).

**Accounting.** The index's `attempts` table has one row per attempt (`started`, `ended`, `cpu_s`,
`wall_s`, `final`), filled from the attempt files by `refresh()`; final rows are never re-read, and
`reindex` rebuilds them. `jobs.cpu_s` stays the latest attempt; totals sum `attempts`.

`started(x)` is true as soon as `x` has an attempt, so jobs that depend on it start in the same
tick that launched `x`.

## The monitor panel

`tui.py` only reads the store, except for the actions the user confirms (cancel, rerun, archive),
which go through `api`. Every refresh calls `refresh_active()`; every fifth one runs a full tick, so
the panel also keeps admission moving. With `read_only` it never ticks and its actions do nothing;
with `no_logs` the log tab returns before any path to `output.log` is opened. The table is rebuilt from the index on each refresh and cells
are only rewritten when they change; with ~200 jobs a refresh takes about 20 ms. Logs are tailed
incrementally (the last 256 KiB on first view). CPU% is the difference between two cumulative CPU
samples, from the cgroup in Tier A and from `/proc` in Tier B.

Archiving is an `archived`/`unarchived` event in the job's log, mirrored in the index's `archived`
column; `ls` and the panel skip archived jobs. Nothing is deleted.

## Observed processes (`adopt`)

An observed job records a process nodus did not start. Each observation is an attempt whose
`launch.json` carries an `adopt` record:
- identity: pid, start time, boot id, hostname (checked to be the user's own process, not a zombie);
- the parent pid, argv and cwd at registration;
- the project's `external_attempt`, if given (the job's `external_id` is in its spec);
- the completion record configured;
- the progress source.

`<store>/observed.json` lists the observed roots (`pid:starttime`) so that each watcher knows which
subtrees belong to another observation.

The shim runs in **watch mode** for it: a stdlib loop that holds a pidfd (or polls `/proc`). Every
2 s it samples the process tree and writes `usage.json`:
- each process's own utime+stime (never its reaped children's: they are counted as themselves);
- per process, the maximum seen;
- subtrees of other observed roots excluded for their whole lifetime.

It also feeds the progress source into the attempt's `progress.jsonl`:
- the log, through tqdm or a regex;
- a JSON snapshot, re-read when its inode, size or mtime changes;
- JSONL, tailed with truncation and rotation handled.

When the process ends, the watcher reads the completion record. Then it writes `exit.json` with
`status: observed_ended`, `exit_code: null`, the completion, and the final usage. It runs no
admission tick (`on_exit` is null) and emits local events if they are enabled.

Invariants:
- **Kept apart from execution.**
  - The watcher has no code path that signals or modifies the process.
  - In the API, `cancel` skips observed jobs for every caller, `_kill_unsupervised` refuses them,
    `rerun` raises, and `set_priority` skips them.
  - `create_job` and the condition resolver refuse an observed job as a dependency, so nothing can
    be scheduled on what an observation reports.
  - Registration writes the job, its attempt and `observed.json`, and starts the watcher. It never
    ticks.
  - `unobserve` stops only the watcher (its unit, or its own verified PID) and removes the root
    from `observed.json`. A SIGTERM to the watcher ends the watching without recording an outcome.
- **No inferred outcomes.** The reconcile verdict comes only from a completion record that is newer
  than the process and, when `attempt_id` is mapped, belongs to this attempt:
  - completed is `succeeded` and failed is `failed`;
  - a checkpoint stop or a pending retry is `unknown`, with termination `checkpoint` or `retry`;
  - anything else is `unknown` with termination `observation_ended`.

  A process exit, even exit 0 from a parent whose child goes on to fail, establishes only that the
  observation ended. `status` re-reads the record while the termination is `observation_ended`,
  so a record written after the process is gone (by a child, or by the owner's bookkeeping) still
  settles the attempt.
- **No ownership.** `managed()` (what `adopt --scan` excludes) lists only the observed PID, not its
  descendants. Observed jobs take 0 slots and no resources.
- **Logical job vs attempts.** `adopt PID --job JOB`, or `--external-id` matching an existing
  observed job in the same project, appends an attempt. Registration accepts it when the job is
  not being watched, or when it re-watches the same (pid, start time) after the watcher died. A
  duplicate `external_attempt` is refused. Nothing is inferred from command lines.

### The blinded view

`blinded.view(home)` never constructs a `Store`. It reads `jobs/*/public.json` (written for every
job at creation: opaque id, project, kind, observed, created), then the last attempt's `shim.json`
(identity, for liveness), `usage.json` and `progress.jsonl`. Of `progress.jsonl` it keeps only
`done`/`total`/fraction and times. Its output keys are a fixed allowlist (`blinded.FIELDS`). The
tests put canaries in argv, the environment, the cwd path, the completion record, progress
messages and step names, logs, names and tags. They check the text, JSON and Python outputs, use
an audit hook to verify which files are opened, and compare a digest of the whole store before and
after.

### Local notifications and future triggers

`events.py` and `_shim.emit_event`. An event is recorded for a settled fact when `notify.json`
says `enabled` and the fact settled after `since` (when they were turned on).

The id is `sha256(store_id:key)[:20]`: unique across stores, and not reversible to a job number.
The key names the fact:
- `obs:JOB:N:ended` for the end of an observation;
- `job:JOB:N:completed` and the like for an outcome from the owner's record;
- `job:JOB:N:STATE` for a run job;
- `job:JOB:N:resolved:STATE` for a recorded outcome.

The file is created with `O_EXCL`, so the watcher, every refreshing command and every restart
agree on a single event. Acknowledgement creates `ID.ack`. Read-only and progress-only processes
never emit.

External delivery (mail, chat, webhooks) and executable triggers are deliberately not
implemented. When they are, they should:
- consume these events, never process exits;
- deliver at least once, keyed by the event id so that a receiver can deduplicate;
- retry with backoff, recording each attempt beside the event and acknowledging only on
  confirmed delivery;
- run triggers as ordinary submitted jobs, with the event id as an idempotency key, so a retried
  trigger cannot start twice;
- leave `observation.ended` unable to start anything that assumes success.

### Acceptance tests

`tests/test_adopt.py` runs a sentinel process with a child. Both record every catchable signal and
keep heartbeats. The tests snapshot nice, scheduling policy, affinity, limits, environment, cgroup,
process group and session, and OOM score, before and after every nodus operation:
- API, bulk and project-wide cancel;
- every CLI command;
- ticks and reindex;
- the panel's actions and its shutdown;
- a stopped watcher, a reopened store, re-watching and unobserving.

`tests/test_observe_gate.py` covers the rest: separation from execution, identity edge cases,
evidence-only outcomes, accounting, the blinded view and notifications.

## Known limitations (0.2.0a)

- **Tier B:**
  - descendants that leave the job's session can only be found while the shim lives;
  - CPU used by children that a `SIGCHLD=SIG_IGN` parent auto-reaps is not counted.
- Slot pools and resources are counted, not measured: nodus doesn't check that a job uses only the
  GPUs it was given, or how much CPU it takes.
- Resources are per store (per user); there is no cross-user coordination yet.
- Windows use local time; a window that crosses a DST change is computed on wall-clock times.
- Flows can't be rerun as a whole yet; rerun individual tasks.
- An observed process's exit code is unknowable; outcomes need the owner's completion record.
  Observation is local to the host it runs on. Observed accounting is sampled (every 2 s), so it
  misses short-lived processes and the CPU after the last sample.
- `ls` and ticks re-evaluate every non-terminal job. That is fine for thousands, untested beyond.
