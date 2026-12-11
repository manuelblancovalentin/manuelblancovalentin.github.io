---
title: "Jobs, names and dependencies"
nav_order: 6
permalink: "/nodus/docs/0.2.0a3/jobs/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/README.md#referring-to-jobs", "https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/README.md#conditions-jobs-that-start-on-logic", "https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/README.md#flows-a-whole-graph-as-one-job"]
generated: "tools/export_docs.py: edit the source, not this file"
---

## Referring to jobs

References are paths, like files: a project holds scopes (`--scope`, which nest like folders),
scopes hold jobs, and flows hold tasks. Every command, condition and flow file accepts:

| Reference | Means |
|---|---|
| `12` | job 12 (scripts get the bare id: `A=$(nodus submit -- ./step1.sh)`) |
| `prep` | the latest job named `prep` here: in the current project (`-p`, `$NODUS_PROJECT`, or the git repo's name) and scope |
| `sweep/prep` | relative: `prep` in scope `sweep`, or task `prep` of a flow named `sweep` |
| `@vision/sweep/prep` | absolute: `@` starts at the root of project `vision` |
| `grid/train` | a matrix task means all of its runs… |
| `grid/train:0` | …and `:` picks one: by position (from 0) |
| `grid/train:lr=0.1` | or by its matrix values (any of them, comma-separated) |

Relative references look in the current scope first, then in each enclosing one. A name is bound to
a job id when you submit, so a typo fails immediately, with a hint if the name exists elsewhere
(`there is one at @vision/prep`). `nodus show` prints a job's full path. Names can't consist only
of digits, which would read as ids, or contain `/`, `:` or `@`. The 0.2.0a0 form
`project::scope::name` is still read for now.

## Conditions: jobs that start on logic

`--when` takes a boolean expression over other jobs' outcomes and over time:

```bash
nodus submit --when 'ok(train) && (failed(check) || done(@vision/baseline))' -- python report.py
nodus submit --when 'ok(run_a) ^ ok(run_b)'  -- ./exactly_one_worked.sh      # xor
nodus submit --when 'started(train)'         -- python monitor.py           # run alongside train
nodus submit --when '!ok(train)'             -- ./cleanup.sh                # only if train did not succeed
nodus submit --when 'ok(prep) && after("02:00")' -- python heavy.py         # and not before 2 am
```

| Atom | True when | False when |
|---|---|---|
| `ok(job)` | the job succeeded | it ended any other way |
| `failed(job)` | it ended without success | it succeeded |
| `done(job)` | it ended, either way | never |
| `started(job)` | it was launched | it ended without ever launching |
| `after("T")` | from time T on | never |
| `before("T")` | until time T | from T on |

Operators: `!`, `&&`, `^` (xor), `||`, in that order of precedence, plus parentheses.
`not`, `and`, `xor` and `or` also work. `--after JOB` is shorthand for `ok(JOB)`,
`--after-any JOB` for `done(JOB)` and `--after-fail JOB` for `failed(JOB)`. Repeated options are
ANDed.

Evaluation uses three-valued logic: each atom is true, false, or not decided yet.
- `ok(a) || ok(b)` starts the job as soon as either succeeds.
- `ok(a) && ok(b)` gives up as soon as either fails.

A job whose condition can no longer become true ends as:
- **`dependency_failed`** when something it needed (`ok(x)`) did not succeed. This propagates down a
  chain in one step.
- **`skipped`** when its branch simply wasn't taken.

Unknown jobs are rejected at submit time.

## Flows: a whole graph as one job

Describe every task once, in TOML or JSON, and pipe it in:

```bash
nodus submit < sweep.toml
python make_sweep.py | nodus submit       # generate flows programmatically
```

```toml
name = "sweep-v3"
max_parallel = 8                 # at most 8 tasks of this flow at once

[defaults]                       # applied to every task
time_limit = "2h"
tags = ["sweep"]

[[task]]
name = "prep"
cmd = ["python", "prep.py"]      # a list runs directly; a string runs through /bin/sh

[[task]]
name = "train"
cmd = "python train.py --lr {lr} --seed {seed}"
matrix = { lr = [0.1, 0.01], seed = [1, 2, 3] }   # 6 tasks: train[lr=0.1,seed=1], ...
after = ["prep"]

[[task]]
name = "report"
cmd = ["python", "report.py"]
when = "done(train) && !failed(prep)"   # a name that expands to several tasks means all of them

[[task]]
name = "alert"
cmd = "notify-send 'sweep failed'"
when = "failed(train) || failed(report)"
```

The flow gets one id:
- `nodus wait`, `nodus cancel` and `nodus ls` treat it as a single job.
- `nodus tree <id>` draws it.

Before anything starts, nodus rejects cycles, unknown names, duplicate names and unknown fields.

**A flow's state** comes from its tasks, by the first rule that applies: some task active →
`running` (or `waiting`); some task `unknown` → `unknown`; the flow was cancelled and some task
did not succeed → `cancelled`; some task failed, timed out, failed to start, was lost, or is
`dependency_failed` (it could not run because a job it required did not succeed, inside or outside
the flow) → `failed`; some task cancelled on its own → `cancelled`; otherwise (every task
succeeded or was `skipped`, a branch deliberately not taken) → `succeeded`. So `--after FLOW` only
runs when every required step really ran.

```text
$ nodus tree 1
flow 1 sweep-v3  succeeded  (10 tasks: 1 skipped, 9 succeeded)
✓ 2 prep  succeeded  4s
├─ ✓ 3 train[lr=0.1,seed=1]  succeeded  41m02s
├─ ...
└─ ✓ 8 train[lr=0.01,seed=3]  succeeded  39m40s
   └─ [done] ✓ 9 report  succeeded  12s
         when: (done(3)✓ && ... && done(8)✓) && !failed(2)✗
      └─ [failed] ↷ 10 alert  skipped
```
