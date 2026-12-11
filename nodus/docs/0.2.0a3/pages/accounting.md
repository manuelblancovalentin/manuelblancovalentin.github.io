---
title: "Reruns and accounting"
nav_order: 10
permalink: "/nodus/docs/0.2.0a3/accounting/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/README.md#reruns-and-accounting"]
generated: "tools/export_docs.py: edit the source, not this file"
---

`nodus rerun JOB` asks for a new attempt of a finished job. Attempts are numbered and kept; nothing
is overwritten.
- **It goes through admission like a new job:** slot pools, priority, the flow's `max_parallel`,
  named resources, and the job's own condition. Until admitted it shows as `waiting`;
  `nodus cancel` withdraws the request (the job goes back to what its last attempt was).
- **Its condition is checked now.** If it can no longer hold (a job it needs failed, a branch was
  not taken: typical of `dependency_failed` and `skipped` jobs), the rerun is refused with the
  reason. Rerun the dependency first, or pass `--ignore-condition` (recorded in the job's events).
  If it is not decided yet, the rerun waits for it.
- **`unknown` jobs cannot be rerun.** `unknown` means nodus cannot tell whether the last attempt is
  still running, so a rerun could run the work twice. Find out, record it with
  `nodus resolve JOB --as failed --note "..."` (or `succeeded`), then rerun.
- **Environment:** a rerun runs with the environment of whoever asks for it, not the original
  submission's, which is deleted as soon as a job starts (it may hold secrets). nodus records who
  asked, from where, which reproducibility variables differ from the submission (`PATH`,
  `VIRTUAL_ENV`, `CONDA_PREFIX`, `CUDA_VISIBLE_DEVICES`...) and which variable names were added or
  removed; `nodus show` prints it, and each attempt records whether it ran with the submission's
  or the requester's environment.

**Accounting** keeps every attempt. `nodus show` lists each attempt's CPU and wall time and the
total over all attempts; `nodus stats` (by project, flow, tag, day, state or name) gives both the
cumulative hours (`CPU-H`, `WALL-H`: every attempt) and the latest-attempt hours. Flows are counted
through their tasks, never twice.
