---
title: "Progress and milestones"
nav_order: 8
permalink: "/nodus/docs/0.2.0a3/progress/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/README.md#progress-and-milestones"]
generated: "tools/export_docs.py: edit the source, not this file"
---

A job reports its own progress by appending lines to the file in `$NODUS_PROGRESS`, which every
attempt gets. nodus only reads it; nothing is sent anywhere, and outside nodus the helpers do
nothing, so the same script runs either way. Written by hand from a shell, use
`"${NODUS_PROGRESS:-/dev/null}"`: outside nodus the variable is unset, and a bare
`>> "$NODUS_PROGRESS"` would fail (and stop a `set -e` script).

```bash
nodus progress 0.42                         # a fraction
nodus progress 3/10                         # counts
nodus progress --steps prep train eval      # declare milestones up front (optional)
nodus progress 5/20 --step train -m "epoch 5"
echo 'train 6/20' >> "${NODUS_PROGRESS:-/dev/null}"   # the same, without nodus in the job
```

```python
import nodus

nodus.steps("load", "train", "evaluate")             # or with weights: nodus.steps(load=1, train=5)
nodus.progress(1.0, step="load")
for batch in nodus.track(loader, step="train"):      # like tqdm: reports i/total every 0.5 s
    ...
nodus.progress(2, 3, step="evaluate", message="val set")
```

- **One model, with or without milestones.** A job that never names a milestone has a single,
  unnamed one; naming them just adds more. A line without a step updates the current milestone.
- **Moving on** to another milestone closes the current one. It then counts as complete; if it
  stopped short of its total, its bar keeps what it reported and says "moved on".
- **Overall progress** is the weighted mean of the milestones (weights default to 1; declared
  milestones not started yet count as 0). The ETA is linear in overall progress since the job
  started.
- **Flows** need nothing: their bar counts their tasks (finished ones as complete, running ones by
  their own progress, skipped ones not at all), and the details show one bar per task.
- **Where it shows:** the panel (a bar per row, and one bar per milestone in the details),
  `nodus ls` (a `PROGRESS` column when any job reports) and `nodus show`. From outside a job,
  `nodus progress 0.5 --job JOB` reports for that job.
- **The file format:** one JSON object per line (`{"step": "train", "done": 3, "total": 10,
  "message": "...", "weight": 2}`, `{"progress": 0.42}`, `{"steps": [...]}`), or the text forms
  `0.42`, `42%`, `3/10`, `train 3/10`. Lines nodus can't read are skipped. Each job also gets
  `$NODUS_JOB` and `$NODUS_ATTEMPT`.
