---
title: "Scheduling and resources"
nav_order: 7
permalink: "/nodus/docs/0.2.0a3/scheduling/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/README.md#slots-and-priorities", "https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/README.md#resources-gpus-licences-boards-and-time-windows"]
generated: "tools/export_docs.py: edit the source, not this file"
---

## Slots and priorities

By default every job starts as soon as its condition holds. To keep a shared machine usable, cap
how many run at once, for the whole store or per project:

```bash
nodus slots 14                 # at most 14 jobs at once (store-wide)
nodus slots 4 -p vision         # and at most 4 of project vision
nodus slots                    # pools, limits, slots in use, jobs queued
nodus slots off -p vision       # remove a limit
```

```text
POOL                       LIMIT   IN USE   QUEUED
store                         14       14        6
project vision                  4        4        3
```

- **Priority** (`-P N`, default 0) decides which ready job starts next: higher first, then the
  oldest. Change it while the job waits with `nodus priority N JOB...` (or `]`/`[` in the panel).
- **Weight** (`--slots N`, default 1) is how many slots a job takes, e.g. `--slots 4` for a job
  that uses four cores. `--slots 0` jobs never wait for a slot.
- **No starvation:** once a job doesn't fit, lower-priority jobs can't overtake it in that pool,
  so a wide job is never starved by a stream of narrow ones.
- **No preemption:** limits only gate admission. Lowering a limit never stops running jobs.
- A job that is ready but held back shows as **`queued`**, with the reason in `nodus show` and the
  panel (`waiting for 1 slot in the store pool (14/14 in use)`).
- In flows, `priority` and `slots` are task fields (or `[defaults]`); `nodus submit -P 5 < flow.toml`
  gives every task that priority. A flow's `max_parallel` still applies on top.

## Resources: GPUs, licences, boards, and time windows

Define what your jobs compete for, then ask for it with `--needs`. Resources belong to your own
store: the counts cover your jobs only, not other users' on the same machine (sharing them between
users is future work).

```bash
nodus resource add gpu --devices 0,1,2,3 --env CUDA_VISIBLE_DEVICES   # 4 GPUs, handed out by id
nodus resource add vivado 2                                           # 2 licence seats
nodus resource add zcu104 1 --window 'MO-FR 14:00-18:00' --window 'daily 22:00-06:00' --on-close stop

nodus submit --needs gpu=2 -- python train.py          # CUDA_VISIBLE_DEVICES=2,3 (two free ones)
nodus submit --needs vivado -n synth -- vivado -mode batch -source synth.tcl
nodus submit --needs zcu104 --time-limit 45m --within-window -- ./program_and_test.sh
nodus resource                                         # capacity, in use, queued, windows
```

```text
NAME             CAPACITY  IN USE  QUEUED  NOW                             DETAILS
gpu                     4       4       2  available                       devices 0,1,2,3 (in use: 0,1,2,3)  -> $CUDA_VISIBLE_DEVICES
vivado                  2       1       0  available
zcu104                  1       0       1  closed; opens 14:00             windows: MO-FR 14:00-18:00; daily 22:00-06:00 (on close: stop)
```

- **Capacity** is how many units can be in use at once. A job starts only when every resource it
  needs has room, in the same priority order (and with the same no-starvation rule) as slots.
- **Devices:** with `--devices`, each job gets specific free ids. They are passed in the variable you
  name (`--env CUDA_VISIBLE_DEVICES`) and always in `NODUS_RESOURCE_<NAME>`, recorded with the
  attempt (`nodus show`), and never given to two running jobs at once.
- **Time windows** (`--window`, repeatable; their union counts): `MO-FR 14:00-18:00`,
  `daily 22:00-06:00` (overnight), `SA,SU` (whole days), or a booking such as
  `2026-12-24T08:00..2026-12-24T12:00`. Outside its windows a resource is unavailable: jobs wait,
  `queued` with `zcu104 window closed; opens 14:00`, and start on their own when it opens.
- **`--within-window`** (with `--time-limit`) only starts a job if it can finish before the window
  closes; otherwise it waits for one that is long enough.
- **When a window closes** on a running job, `--on-close warn` (default) records it in the job's
  evidence; `--on-close stop` stops the job (state `cancelled`, termination `stopped_by_policy`,
  exit code 122).
- In flows, `needs` (`{ gpu = 1 }`) and `within_window` are task fields. A rerun waits for its
  resources like a new job, and gets an allocation of its own.
- Resources are per store, so per user. Sharing a physical board between several users needs a
  shared calendar; that comes later.
