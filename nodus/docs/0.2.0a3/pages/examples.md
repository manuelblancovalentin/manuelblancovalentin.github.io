---
title: "Synthetic examples"
nav_order: 18
permalink: "/nodus/docs/0.2.0a3/examples/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/docs/examples.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

Every example here uses made-up workloads, and each script runs in a throw-away store, so you can
try it without touching real work.

## A sweep as a flow

[`docs/demo/project/`](https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/docs/demo/project) holds a tiny synthetic project: `prep.py`, `train.py` (which
reports progress), `report.py`, and `sweep.toml`, a flow with a matrix of training runs.

```bash
cd docs/demo/project
export NODUS_HOME=$(mktemp -d)        # a throw-away store
nodus submit < sweep.toml
nodus tree sweep                      # the graph, with conditions
nodus                                 # watch it in the panel; q quits
```

## Passive observation, end to end

[`tools/demo_observe.py`](https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/tools/demo_observe.py) starts its own disposable processes, observes
them in a temporary store, and prints what nodus shows:
- a parent that exits 0 while its child fails;
- a run stopped at a checkpoint and resumed under a new PID;
- the blinded view;
- local notifications;
- `unobserve` leaving the process running.

At the end it kills its processes and deletes the store.

```bash
python tools/demo_observe.py
```

## The README recordings

The terminal animations in the README are recorded from a real shell and the real panel by
[`docs/demo/record.py`](https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/docs/demo/record.py), in a throw-away `HOME`. Re-record them after UI changes:

```bash
pip install -e '.[demo]'     # plus ffmpeg on PATH
python docs/demo/record.py   # writes docs/imgs/demo-cli.gif, demo-watch.gif and watch.png
```

## Small recipes

```bash
# run after another job, whatever its outcome, and only at night
nodus submit --when 'done(train) && after("22:00")' -- python cleanup.py

# a job that reports progress without depending on nodus being installed in its environment
nodus submit -n count -- sh -c 'for i in $(seq 1 10); do echo "$i/10" >> "${NODUS_PROGRESS:-/dev/null}"; sleep 1; done'

# give each training run one of four GPUs
nodus resource add gpu --devices 0,1,2,3 --env CUDA_VISIBLE_DEVICES
nodus submit --needs gpu=1 -- python train.py --seed 1
```
