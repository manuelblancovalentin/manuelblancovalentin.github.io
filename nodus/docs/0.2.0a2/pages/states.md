---
title: "States, failures, recovery and reruns"
nav_order: 8
permalink: "/nodus/docs/0.2.0a2/states/"
nodus_version: "0.2.0a2"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a2/docs/states.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

A job's state is the state of its **latest attempt**. Attempts are numbered, immutable records:
reruns add attempts and never rewrite earlier ones. nodus reports a state only when it has
evidence for it, and `nodus show JOB` prints that evidence.

## The states

| State | Meaning | Evidence |
|---|---|---|
| `waiting` | not launched: its condition is not met yet, or it is queued for a slot or resource | its condition, and why it is queued |
| `starting` | being launched | an intent record, no supervisor record yet |
| `running` | its supervisor is alive and running it | the supervisor's record, a live PID and start time |
| `stopping` | a stop was requested and is in progress | a cancellation event |
| `running_unsupervised` | the supervisor died, but the job's processes are alive | its processes, verified by start time |
| `succeeded` | exited with code 0 | the exit record written by its supervisor |
| `failed` | exited non-zero, or was killed by a signal | the exit record |
| `cancelled` | stopped at a user's request | a cancellation event and the exit record |
| `timed_out` | stopped by its `--time-limit` | the exit record |
| `failed_to_start` | the command could not be executed | the supervisor's error record |
| `lost` | its processes are gone and there is no exit record (reboot, killed supervisor) | no processes, no exit record, and a boot id that changed or a supervisor that died |
| `unknown` | nodus cannot establish what happened, for example an observed process that ended | the evidence lines say what is missing |
| `dependency_failed` | can never start: a job it required (`ok(x)`) did not succeed | the condition, with the part that failed |
| `skipped` | can never start: its branch was not taken, or a `before()` time passed | the condition |

`succeeded` and `failed` come only from an exit record. When nodus can't tell, the answer is
`lost` or `unknown`, never a guess.

## Exit codes of `nodus run` and `nodus wait`

`succeeded` and `failed` give the job's own exit code (128+N if it was killed by signal N). The
other states have fixed codes:

| Code | State |
|---|---|
| 120 | cancelled |
| 121 | timed_out |
| 122 | stopped by policy (a resource window closed with `--on-close stop`) |
| 123 | dependency_failed or skipped |
| 124 | failed_to_start |
| 125 | lost |
| 126 | unknown |

## Recovery

There is no daemon to recover. Every `nodus` command re-evaluates active jobs from their files
and from `/proc`.

- **After a reboot**, jobs that were running become `lost`: the boot id changed and no exit
  record exists. Jobs that were waiting stay waiting and start at the next admission.
- **If a supervisor is killed** while its job keeps running, the job is `running_unsupervised`.
  `nodus cancel JOB` still stops it safely: it signals only the job's cgroup (tier A), or PIDs
  verified against their recorded start times.
- **If the index is damaged**, `nodus reindex` rebuilds it from the files, which are the truth.
- **A `lost`, `unknown` or `running_unsupervised` attempt** can be given an outcome by a person:
  `nodus resolve JOB --as succeeded|failed --note "why"`. The resolution is recorded beside the
  attempt, never in place of it, and `ls` marks it with `*`.

## Reruns

`nodus rerun JOB` requests a new attempt of a finished job.

- **Admission, as for a new job.** The rerun waits for:
  - slots, priority and the flow's `max_parallel`;
  - named resources;
  - the job's own condition.

  It shows as `waiting` until admitted, and `nodus cancel` withdraws the request.
- **Its condition is checked at once.** If the condition can no longer hold, the rerun is refused
  with the reason, unless `--ignore-condition` is given, which is recorded.
- **`unknown` jobs can't be rerun**: the last attempt might still be running. Resolve it first.
- **Observed jobs can't be rerun**: nodus never runs or restarts work it did not start.
- **Environment.** A rerun runs with the environment of whoever requests it. nodus records the
  differences from the original submission, and `nodus show` prints them.
- **History.** Each attempt keeps its own CPU and wall time. `nodus stats` reports both the
  cumulative total and the latest attempt.

Automatic retries are not implemented: a failed job stays failed until someone reruns it.

## Flows

A flow's state comes from its tasks, by the first rule that applies:
1. some task is active: `running` (or `waiting`);
2. some task is `unknown`: `unknown`;
3. the flow was cancelled and some task did not succeed: `cancelled`;
4. some task failed, timed out, failed to start, was lost, or is `dependency_failed`: `failed`;
5. some task was cancelled on its own: `cancelled`;
6. otherwise (every task succeeded or was skipped): `succeeded`.

The full state machine and recovery rules are in [design.md](/nodus/docs/0.2.0a2/design/).
