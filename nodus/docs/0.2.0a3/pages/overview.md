---
title: "Overview"
nav_order: 1
permalink: "/nodus/docs/0.2.0a3/overview/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/docs/overview.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

**nodus runs, watches and remembers long-running jobs on a Linux machine you share but don't
administer.** No root, no daemon. Each job runs under its own small supervisor, and its outcome is
reported only from evidence.

## Who it is for

- Researchers and engineers running parameter sweeps, training runs, simulations or EDA tool
  flows on a shared workstation or server, without a cluster scheduler.
- Anyone who has lost track of `nohup … &` jobs, tmux windows and chain scripts, and wants to know
  later what ran, what it cost and how it ended.
- People who script their work: everything is available from the shell, from Python, and to
  coding agents (the [agent skills](https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/skills/README.md)).

It is not a cluster scheduler, not a workflow language, and not an experiment tracker. It works
on one machine, as one user.

## What it does (0.2.0a3)

Every item here is covered by the automated test suite. The *Tests* column names the files.

| Capability | What you get | Tests |
|---|---|---|
| Supervised jobs | Each job runs in its own `systemd --user` unit (tier A) or under a detached supervisor (tier B), survives logout (with linger), and is recorded in plain files | `test_lifecycle.py` |
| Evidence-based states | `succeeded`/`failed` only from a real exit code; otherwise `lost`, `unknown` or `running_unsupervised`, with evidence lines | `test_lifecycle.py`, `test_flows_cli.py` |
| Whole process trees | Cancellation and CPU accounting cover every descendant, daemonized children included (exact with tier A) | `test_lifecycle.py`, `test_review.py` |
| Dependencies and conditions | `--after`, and `--when 'ok(a) && !failed(b) && after("02:00")'` with three-valued logic | `test_conditions.py`, `test_flows_cli.py` |
| Flows | A whole graph from TOML/JSON/Python, with matrix expansion and `max_parallel` | `test_flows_cli.py`, `test_session.py` |
| Names and scopes | `@project/scope/name` references, bound at submit time | `test_names.py` |
| Slots and priorities | Store-wide and per-project limits, weights, no starvation, no preemption | `test_slots.py` |
| Named resources | GPUs and other devices handed out by id, licence counts, time windows | `test_resources.py` |
| Progress and ETAs | Jobs report progress (CLI, Python, or a line in a file); bars and ETAs everywhere | `test_progress.py` |
| Reruns and history | Numbered attempts, never overwritten; reruns go through admission; per-attempt and cumulative CPU/wall hours | `test_lifecycle.py`, `test_review.py`, `test_flows_cli.py` |
| Live panel | A terminal dashboard: tree of jobs, logs, process trees, dependency graphs | `test_tui.py` |
| Passive observation | `nodus adopt PID`: watch a process nodus did not start, without ever acting on it | `test_adopt.py`, `test_observe_gate.py` |
| Blinded view | `nodus blinded`: opaque ids, liveness, counters and usage only | `test_observe_gate.py` |
| Local notifications | `nodus notify`: opt-in, deduplicated events in the store, explicit acknowledgement | `test_observe_gate.py` |
| Read-only monitoring | `--read-only`, `--no-logs`, `--progress-only` | `test_review.py`, `test_review2.py`, `test_observe_gate.py` |
| Python API | Everything above from `import nodus` | `test_session.py` |

`python -m pytest -q` runs all of them.

**Not implemented** (designed, or planned): delivering notifications outside the store, triggers
that run jobs on events, sharing resources between users, budgets, and Slurm or SSH backends. See
the [roadmap](https://github.com/manuelblancovalentin/nodus#roadmap).

## Supported environments

- **Linux** with `/proc`, on Python 3.10–3.14. CI runs on Ubuntu, and development is on Fedora.
  Other distributions with a recent kernel are expected to work, but are untested.
- **Tier A** needs cgroup v2 and a reachable systemd user manager. Otherwise nodus uses **tier B**,
  where descendants that leave the job's session can only be found while its supervisor lives.
  `nodus doctor` tells you which tier you get.
- Not supported: macOS, Windows and the BSDs (nodus refuses to run, before touching anything).
  WSL 2 is untested.

Known limitations are listed in [troubleshooting.md](/nodus/docs/0.2.0a3/troubleshooting/#known-limitations).

## Relation to legacy nodus 0.1.x

0.2 is a complete rewrite under the same name. It is not compatible with 0.1.x, and it neither
reads nor changes 0.1.x data. See [install.md](/nodus/docs/0.2.0a3/install/#legacy-nodus-01x).
