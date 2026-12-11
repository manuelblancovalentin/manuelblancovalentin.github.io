---
title: "Observing processes nodus did not start"
nav_order: 11
permalink: "/nodus/docs/0.2.0a3/observation/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/docs/observation.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

Work started outside nodus (a `nohup python train.py &` from last week, or another tool's
runner) can be **observed**. It shows up as a job in `ls`, `show` and the panel, with its progress
and resource use.

```bash
nodus adopt --scan                      # your background processes nodus does not know
nodus adopt 4242 -n train -p vision --completion-file runs/a/done.json --progress-from tqdm
nodus observations                      # list: identity, liveness, attempts, outcome
nodus show @vision/train                # inspect: ancestry, attempts, accounting
nodus unobserve @vision/train           # forget the watch; the process is not touched
```

The Python API has the same operations: `nodus.adopt()`, `nodus.observations()`,
`Job.observation`, `nodus.unobserve()`.

**Observation is kept apart from execution.** For an observed process and its descendants, nodus
never signals, cancels, suspends, restarts, retries, renices, reparents or limits anything.

- `cancel` refuses it, from any caller: one job, a bulk or project-wide cancel, the panel, Python.
- `rerun` and `priority` refuse it too.
- It claims no slots and no named resources.
- No job can depend on it: `--after`, `--when`, flow files and Python conditions refuse it.
- Registering starts nothing: no admission of queued jobs, and neither does the end of an
  observation.
- `unobserve` only removes the watch.

A small watcher runs beside the process and reads only `/proc` and files.

- **Identity.** host, boot id, PID and start time, and only your own processes. The watcher holds
  a pidfd where the kernel supports one. A reused PID is never mistaken for the process, a zombie
  or a process you cannot inspect is refused, and after a reboot the observation ends `unknown`.
- **A vanished process ends only the observation.** nodus cannot see the exit code of a process
  it did not start, and a process ending, even with exit 0, does not show that the work succeeded:
  a parent can exit 0 while its child fails. Without evidence the job ends `unknown`, and you can
  record the outcome with `nodus resolve`.
- **Outcomes come from the owning system's record.** `--completion-file done.json` names a JSON
  record its owner writes:
  - `exit_code` / `returncode`;
  - or `status`: `completed`/`ok`… (succeeded), `failed`/`error`… (failed),
    `checkpoint`/`preempted`/`capped`… (stopped at a checkpoint), `retry`/`requeued`… (a retry is
    pending);
  - `--completion-map status=result.state,attempt_id=run.attempt` points at other fields. With
    `attempt_id`, a record for another attempt is ignored.

  A record older than the process is ignored. A record that lands after the process is gone (a
  child still finishing) still settles the job. A checkpoint stop or pending retry leaves the
  job `unknown` until a later attempt's record says otherwise.
- **Logical jobs and attempts.** Each observed PID is an attempt of a logical job. A run resumed
  under a new PID becomes the next attempt with `nodus adopt NEW_PID --job JOB`, or with the
  project's own stable `--external-id` (and `--external-attempt` for its attempt id; a duplicate is
  refused). nodus never infers a replacement from a command line.
- **Three distinct relationships.** `show` and `observations` keep them apart:
  - ancestry: the parent PID, and whether that parent is itself observed;
  - logical grouping: the job, its attempts and external ids;
  - dependencies: always none.
- **Accounting is sampled, and marked partial.** CPU and memory come from `/proc` every 2 s.
  Processes shorter than that, and CPU after the last sample, are missed. When a child has its own
  observation, its CPU counts only there, never also in its parent's. A process that could not be
  sampled shows `unavailable`, not zero.
- **Progress from what it already writes**, without changing it:
  - `--progress-from tqdm`: tqdm bars in its log;
  - `--progress-regex 'epoch (?P<done>\d+)/(?P<total>\d+)'`: lines in its log;
  - `--progress-file state.json`: a JSON snapshot it rewrites;
  - `--progress-file events.jsonl`: append-only JSON events.

  With `--progress-map done=state.epoch,total=cfg.epochs,step=phase` you map its field names
  (dotted paths) to nodus' own: `progress`, `percent`, `done`, `total`, `step`, `message`,
  `steps`. The log is its stdout when that is a file, or `--log FILE`.

`--dry-run` shows what would be recorded. Registration and `unobserve` are refused in read-only
and progress-only modes.

## The blinded view

For a blinded project, `progress-only` is not enough. `nodus blinded` (or `nodus.blinded_view()`)
is an **allowlist** instead. It shows only:

- an opaque id;
- neutral liveness: `not started`, `alive` or `not alive`;
- timestamps;
- numeric progress counters;
- resource use.

```bash
nodus blinded -p trial            # or --json
```

It never shows names, commands, arguments, environments, paths, tags, states, exit codes,
evidence, progress messages, step names, logs or outcomes. `not alive` does not say how anything
ended.

It reads only four kinds of file: `public.json`, `shim.json`, `usage.json`, and the numbers in
`progress.jsonl`. It never opens the index, job output or outcome records. It changes nothing: no
admission, no launch, no progress write, no acknowledgement, and no write of any kind.

## Notifications

Opt-in local events, with `observation.ended` kept apart from confirmed outcomes: see
[notifications.md](/nodus/docs/0.2.0a3/notifications/).
