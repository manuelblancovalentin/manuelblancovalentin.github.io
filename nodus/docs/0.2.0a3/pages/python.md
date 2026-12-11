---
title: "Python API guide"
nav_order: 15
permalink: "/nodus/docs/0.2.0a3/python/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/README.md#python-api"]
generated: "tools/export_docs.py: edit the source, not this file"
---

```python
import nodus
from nodus import JobManager, Project, Scope

with JobManager():                                   # the store (default ~/.local/state/nodus)
    with Project("vision", tags=["v3"]):              # project + defaults for everything inside
        with Scope("sweep", time_limit="2h"):        # a namespace inside the project; scopes nest
            a = nodus.submit(["python", "prep.py"], name="prep")
            b = nodus.submit("python check.py", name="check")
            c = nodus.submit("python train.py", when=a & ~b)           # ok(prep) && !ok(check)
            d = nodus.submit("python report.py", when=c.done | b.failed)
            e = nodus.submit("python heavy.py", when=a & nodus.after("02:00"))
            sweep = nodus.flow({"name": "grid", "task": [               # same schema as flow files
                {"name": "run", "cmd": "python run.py --lr {lr}", "matrix": {"lr": [0.1, 0.01]}}]})
            result = d.wait()        # {'state': 'succeeded', 'cpu_s': ..., 'evidence': [...], ...}
```

- **Conditions** use Python's operators: `&` (and), `|` (or), `^` (xor) and `~` (not).
- **A `Job` in a condition** means "it succeeded". `job.ok`, `job.failed`, `job.done` and
  `job.started` give the other atoms.
- **Strings work too:** `when="ok(prep) && failed(@other/job)"`.
- **`and`/`or`/`not` and `if job:`** raise an error instead of silently ignoring the job's state.
- **A `Job` is an `int`** (its id) with `.state`, `.wait()`, `.cancel()`, `.logs()`, `.rerun()` and
  `.children()`.
- **Resources:** `nodus.add_resource("gpu", devices=[0, 1], env="CUDA_VISIBLE_DEVICES")`,
  `nodus.resources()`; `submit(..., needs={"gpu": 1}, within_window=True)`; `job.alloc` gives the
  devices a job got.
- **Slots and priorities:** `nodus.set_slots(14)`, `nodus.set_slots(4, project="vision")`,
  `nodus.slots()`; `submit(..., priority=5, slots=2)` (also as context defaults);
  `job.set_priority(9)` and `job.queue` (why it is waiting).
- **Progress (inside a job):** `nodus.progress(0.4)`, `nodus.progress(3, 10, step="train")`,
  `nodus.steps("prep", "train")`, `for x in nodus.track(items, step="train")`.
- **Looking jobs up:** `nodus.job("prep")` (or `"@vision/sweep/prep"`; `job.ref` gives a job's path) returns one job and `nodus.jobs(state="failed")`
  returns a list.

`import nodus` is side-effect free: it sets up no logging, touches no RNG, prints nothing and is
lazily loaded.
