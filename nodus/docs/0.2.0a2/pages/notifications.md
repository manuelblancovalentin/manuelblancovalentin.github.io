---
title: "Local notifications"
nav_order: 11
permalink: "/nodus/docs/0.2.0a2/notifications/"
nodus_version: "0.2.0a2"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a2/docs/notifications.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

nodus 0.2.0a2 records **local** notifications: events written as files in the store. It sends
nothing anywhere: no email, chat or webhooks. Triggers that run jobs on events are not
implemented either. Both are described as future work at the end of this page.

## Turning them on

They are off by default, per store:

```bash
nodus notify on                     # record events from now on
nodus notify status                 # on/off, unacknowledged count, blinded projects
nodus notify                        # list unacknowledged events
nodus notify --all --json           # every event, as JSON
nodus notify ack 3f9c2a             # acknowledge by id, or a unique prefix of one
nodus notify off
```

Facts that settled before notifications were turned on are not announced afterwards. From
Python, use `nodus.notifications()` and `nodus.acknowledge(ids)`.

## What gets recorded

| Event | Meaning |
|---|---|
| `observation.ended` | an observed process is gone. **This is not an outcome**: the work may have succeeded, failed, or stopped to resume later. |
| `job.completed`, `job.failed` | an observed job's owner recorded this outcome in its completion record |
| `job.checkpoint`, `job.retry` | its owner stopped it to resume later, or will retry it |
| `job.succeeded`, `job.failed`, `job.cancelled`, `job.lost`, `job.unknown`, ... | a job nodus runs reached this state |
| `job.resolved_succeeded`, `job.resolved_failed` | someone recorded an outcome with `nodus resolve` |
| `activity.ended` | blinded projects only: something ended. It carries an opaque id and a time, nothing else |

## Guarantees

- **One event per fact.** An event's id is derived from the store's id and the fact, such as
  "job 12, attempt 3, observation ended". Its file is created exclusively. The watcher, every
  command that refreshes the job, concurrent processes, retries and restarts all produce exactly
  one event for that fact, and an acknowledged event is never recorded again.
- **Durable.** Events are files in `<store>/events/`. They survive restarts, and stay until you
  acknowledge them. Acknowledging creates `<id>.ack` beside the event and deletes nothing.
- **Explicit acknowledgement.** Listing never acknowledges.
- **Read-only modes don't write.** A process with `--read-only` or `--progress-only` records no
  events, and can't acknowledge them.
- **When events are recorded:**
  - for observed jobs, the watcher records them as soon as the process ends;
  - for jobs nodus runs, the next command that looks at the job records them (`ls`, `wait`, the
    panel). With nothing running and nobody looking, an event waits.

## Blinded projects

```bash
nodus notify on --blinded trial
```

Events of project `trial` are reduced to `activity.ended` with the job's opaque id. Names,
references, job numbers, outcomes and the event's key are all left out. See
[observation.md](/nodus/docs/0.2.0a2/observation/#the-blinded-view).

## Not implemented: delivery and triggers

When they are built, delivery to other channels and triggers should keep these properties:
- **Driven by events only.** Never by process exits, so `observation.ended` can never start work
  that assumes success.
- **At-least-once.** Messages are keyed by the event id, so receivers can deduplicate.
- **Retries** with backoff, every attempt recorded beside the event. Acknowledgement stays
  explicit.
- **Triggers as ordinary submitted jobs**, made idempotent with the event id: a trigger runs at
  most once per event.
