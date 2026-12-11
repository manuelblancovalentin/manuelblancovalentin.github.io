---
title: "Python API reference"
nav_order: 16
permalink: "/nodus/docs/0.2.0a2/python-reference/"
nodus_version: "0.2.0a2"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a2/docs/reference/python.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

Generated from the code by `tools/gen_reference.py`; do not edit by hand. Everything here
is importable as `nodus.NAME`; the module docstring below is the overview.

```text
nodus: a project-oriented job manager and process monitor for shared Linux servers.

``import nodus`` is cheap and has no side effects (no logging setup, no RNG use, no output).

::

    import nodus
    from nodus import JobManager, Project, Scope

    with JobManager():
        with Project("demo"), Scope("sweep", time_limit="2h"):
            a = nodus.submit(["python", "prep.py"], name="prep")
            b = nodus.submit("python check.py", name="check")
            c = nodus.submit("python train.py", when=a & nodus.NOT(b))
            c.wait()

See ``nodus.session`` for the full API.
```

## `nodus.Store`

```python
class Store(home: 'str | None' = None)
```

(undocumented)

Low level: the store's files and index. Its methods are internal and may change in any release (see docs/compatibility.md); use the functions below instead.

## `nodus.UnsupportedPlatformError`

```python
class UnsupportedPlatformError
```

(undocumented)



## `nodus.StoreVersionError`

```python
class StoreVersionError
```

The store was written by a newer, incompatible nodus.



## `nodus.JobManager`

```python
class JobManager(home: 'str | None' = None, *, project: 'str | None' = None, **defaults)
```

A store (``home``: default $NODUS_HOME or ~/.local/state/nodus) plus defaults.

Usable as a context manager (everything inside uses it) or directly (``jm.submit(...)``).

### `JobManager.cancel(self, js)`

Same as [`nodus.cancel`](#noduscancel), on this manager's store and defaults.

### `JobManager.close(self) -> 'None'`

Close this manager's store (its index connection).

### `JobManager.flow(self, spec, **kw) -> 'Job'`

Same as [`nodus.flow`](#nodusflow), on this manager's store and defaults.

### `JobManager.job(self, ref) -> 'Job'`

Same as [`nodus.job`](#nodusjob), on this manager's store and defaults.

### `JobManager.jobs(self, **kw) -> 'list[Job]'`

Same as [`nodus.jobs`](#nodusjobs), on this manager's store and defaults.

### `JobManager.submit(self, cmd, **kw) -> 'Job'`

Same as [`nodus.submit`](#nodussubmit), on this manager's store and defaults.

### `JobManager.wait(self, js, **kw)`

Same as [`nodus.wait`](#noduswait), on this manager's store and defaults.

## `nodus.Project`

```python
class Project(name: 'str', **defaults)
```

Jobs submitted inside belong to *name*; keyword args are defaults (tags, cwd, ...).

## `nodus.Scope`

```python
class Scope(name: 'str', **defaults)
```

A namespace inside the current project. Scopes nest: Scope("a") inside Scope("b") is
``b/a``. Bare names in conditions look in the current scope first, then outwards.

## `nodus.Job`

```python
class Job(job_id: 'int', store=None)
```

Handle to a job. It *is* its id (an int), with convenience methods.

### `Job.alloc` (property)

Resources the latest attempt was given: {'gpu': {'n': 2, 'devices': ['0', '1']}}.

### `Job.cancel(self) -> 'str'`

Same as [`nodus.cancel`](#noduscancel), on this manager's store and defaults.

### `Job.children(self) -> 'list[Job]'`

Tasks of a flow.

### `Job.done` (property)

Condition: this job ended.

### `Job.failed` (property)

Condition: this job ended without success.

### `Job.id` (property)

The job's numeric id in its store.

### `Job.log_path` (property)

The latest attempt's output file, if the job has run.

### `Job.logs(self) -> 'str'`

The latest attempt's output (refused under NODUS_NO_LOGS).

### `Job.name` (property)

The job's name, if it has one.

### `Job.observation` (property)

An observed job's identity per attempt, ancestry, liveness, accounting and outcome.

### `Job.ok` (property)

Condition: this job succeeded (for when=).

### `Job.priority` (property)

The job's admission priority (higher starts first).

### `Job.queue` (property)

Why a ready job is still waiting (no free slot, flow at max_parallel), else None.

### `Job.ref` (property)

Absolute reference, e.g. '@vision/sweep/train'.

### `Job.rerun(self, ignore_condition: 'bool' = False) -> 'str'`

Request a new attempt; it goes through admission like a new job. Returns the state
(``waiting`` until admitted). See :func:`nodus.api.rerun` for the rules.

### `Job.set_priority(self, n: 'int') -> 'str'`

Change the priority while the job waits (a flow: its waiting tasks).

### `Job.spec` (property)

The job's recorded specification (command, directory, conditions, limits...).

### `Job.started` (property)

Condition: this job started.

### `Job.state` (property)

The job's current state, re-evaluated from its records.

### `Job.status(self) -> 'dict'`

Same as [`nodus.status`](#nodusstatus), on this manager's store and defaults.

### `Job.unobserve(self) -> 'str'`

Stop observing (an adopted job); the process is not touched.

### `Job.wait(self, timeout: 'float | None' = None) -> 'dict'`

Same as [`nodus.wait`](#noduswait), on this manager's store and defaults.

## `nodus.Cond`

```python
class Cond(node)
```

A launch condition. Combine with ``&``, ``|``, ``^``, ``~``.

## `nodus.submit(cmd, *, name: 'str | None' = None, when=None, after=None, project: 'str | None' = None, scope: 'str | None' = None, **options) -> 'Job'`

Submit a command (list = argv, str = shell). Returns a :class:`Job`.

Options (also settable as defaults on JobManager/Project/Scope): cwd, tags, time_limit,
grace, tier, allow_daemons, env (extra variables), shell.

## `nodus.flow(spec, *, name: 'str | None' = None, project: 'str | None' = None, scope: 'str | None' = None, max_parallel: 'int | None' = None, tier: 'str | None' = None, cwd: 'str | None' = None, priority: 'int | None' = None) -> 'Job'`

Submit a flow: a dict (same schema as the TOML/JSON files) or TOML/JSON text.

## `nodus.job(ref) -> 'Job'`

Look a job up by id or name (``prep``, ``sweep/prep``, ``@proj/sweep/prep``, ``flow/train:0``).

## `nodus.jobs(*, project: 'str | None' = None, scope: 'str | None' = None, state: 'str | None' = None, name: 'str | None' = None, include_tasks: 'bool' = False, limit: 'int | None' = None) -> 'list[Job]'`

Jobs in the store, oldest first. Defaults to the current project/scope context.

## `nodus.wait(js, timeout: 'float | None' = None) -> 'dict[int, dict]'`

Wait for jobs (Jobs, ids or names). Returns {id: status}.

## `nodus.cancel(js) -> 'list[tuple[int, str]]'`

Cancel jobs (ids, references or Job objects); observed jobs are refused. Returns (id, outcome) pairs.

## `nodus.status(j) -> 'dict'`

A job's full status: state, evidence, attempt, times, usage.

## `nodus.ok(x) -> 'Cond'`

Condition: *x* (a job, reference or id) succeeded.

## `nodus.failed(x) -> 'Cond'`

Condition: *x* ended without success (failed, cancelled, lost...).

## `nodus.done(x) -> 'Cond'`

Condition: *x* ended, whatever the outcome.

## `nodus.started(x) -> 'Cond'`

Condition: *x* has started (its first attempt was launched).

## `nodus.after(t) -> 'Cond'`

True from time *t* on: 'HH:MM' (next occurrence), 'YYYY-MM-DD HH:MM', datetime, or epoch.

## `nodus.before(t) -> 'Cond'`

True until time *t*: 'HH:MM' (next occurrence), 'YYYY-MM-DD HH:MM', datetime, or epoch.

## `nodus.NOT(x) -> 'Cond'`

Condition: *x* is false (once it is known).

## `nodus.AND(*xs) -> 'Cond'`

Condition: all of *xs* are true.

## `nodus.OR(*xs) -> 'Cond'`

Condition: at least one of *xs* is true.

## `nodus.XOR(*xs) -> 'Cond'`

Condition: exactly one of *xs* is true.

## `nodus.set_slots(n: 'int | None', *, project: 'str | None' = None) -> 'dict[str, int]'`

Limit how many jobs run at once: store-wide, or for one project (n=None removes the limit).
Returns all limits ({'': store-wide, 'project': ...}).

## `nodus.slots() -> 'list[dict]'`

Slot pools: [{'pool', 'label', 'limit', 'used', 'queued'}, ...].

## `nodus.add_resource(name: 'str', capacity: 'int | None' = None, *, devices=None, env: 'str | None' = None, windows=None, on_close: 'str | None' = None) -> 'dict'`

Define (or update) a named resource jobs can need: ``add_resource("gpu", devices=[0, 1],
env="CUDA_VISIBLE_DEVICES")``, ``add_resource("vivado", 2)``,
``add_resource("zcu104", 1, windows=["MO-FR 14:00-18:00"], on_close="stop")``.

## `nodus.remove_resource(name: 'str') -> 'None'`

Remove a named resource definition (`nodus resource rm`).

## `nodus.resources() -> 'list[dict]'`

[{'name', 'capacity', 'used', 'queued', 'devices', 'held', 'windows', 'open', 'change', ...}]

## `nodus.progress(value: 'float | None' = None, total: 'float | None' = None, *, step: 'str | None' = None, message: 'str | None' = None, weight: 'float | None' = None) -> 'bool'`

Report progress from inside a job. ``progress(0.42)`` is a fraction; ``progress(3, 10)``
counts; ``step="train"`` names the milestone (moving to another one closes the current).
Outside nodus it does nothing and returns False, so scripts run the same without it.

## `nodus.steps(*names, **weights) -> 'bool'`

Declare the milestones up front, so the ones not started yet show too:
``nodus.steps("prep", "train", "eval")``, or with weights ``nodus.steps(prep=1, train=5)``.

## `nodus.track(iterable, total: 'int | None' = None, *, step: 'str | None' = None, every: 'float' = 0.5)`

Wrap a loop, like tqdm: reports i/total at most every *every* seconds, and at the end.

## `nodus.adopt(pid: 'int', *, job=None, external_id=None, external_attempt=None, name: 'str | None' = None, project: 'str | None' = None, scope: 'str | None' = None, completion_file: 'str | None' = None, completion_map: 'str | None' = None, log: 'str | None' = None, progress_from: 'str | None' = None, progress_regex: 'str | None' = None, progress_file: 'str | None' = None, progress_format: 'str | None' = None, progress_map: 'str | None' = None, tags=()) -> 'Job'`

Register an observation of a running process nodus did not start (see ``nodus adopt --help``).
nodus never signals, schedules or retries it, and registering starts nothing. *job* or
*external_id*: add it as the next attempt of that observed job.

## `nodus.observations(project: 'str | None' = None, active: 'bool' = False) -> 'list[dict]'`

Observed jobs: identity of each attempt, ancestry, liveness, accounting, outcome.

## `nodus.unobserve(jobs) -> 'list[tuple[int, str]]'`

Stop observing (forget the watch); the processes are not touched.

## `nodus.blinded_view(project: 'str | None' = None, home: 'str | None' = None) -> 'list[dict]'`

The allowlist view (``nodus blinded``): opaque ids, liveness, counters, usage. No effects:
it opens no store (pass *home*, or it uses the current manager's, else the default).

## `nodus.notifications(unacknowledged: 'bool' = True) -> 'list[dict]'`

Local notifications recorded in this store, oldest first (`nodus notify`). Read-only.

## `nodus.acknowledge(event_ids) -> 'list[tuple[str, str]]'`

Acknowledge notifications by id or unique prefix (`nodus notify ack`). Idempotent.
