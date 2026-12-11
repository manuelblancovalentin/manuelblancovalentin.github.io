---
title: "CLI reference"
nav_order: 16
permalink: "/nodus/docs/0.2.0a3/cli-reference/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/docs/reference/cli.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

Generated from the code by `tools/gen_reference.py`; do not edit by hand. `man nodus` and
`nodus COMMAND --help` give the same information.

## nodus

```text
usage: nodus [-h] [--version] [--home HOME] [--read-only] [--no-logs] [--progress-only]
             COMMAND ...

Project-oriented job manager and process monitor for shared Linux servers.

positional arguments:
  COMMAND
    submit         submit a command or a flow; prints the job id
    run            submit a command and wait for it (exit code is the job's)
    ls             list jobs
    show           details, evidence and provenance of a job
    tree           dependency graph of a flow, or of the jobs connected to a job
    logs           print (or follow) a job's output
    wait           wait for jobs; exit code of the first that did not succeed
    cancel         cancel jobs or flows (whole process tree)
    slots          show or set how many jobs may run at once (store-wide or per project)
    resource       named resources jobs can need: GPUs, licences, boards, with time windows
    progress       report progress from inside a job (milestones optional)
    adopt          register an observation of a running process nodus did not start (or --scan for
                   candidates)
    observations   list observed jobs: process identity, liveness, attempts, outcome
    blinded        allowlist view for blinded projects: opaque ids, liveness, counters, usage
    notify         local notifications (opt-in): on/off, list, acknowledge
    unobserve      stop observing processes adopted with `nodus adopt` (they are not touched)
    priority       change the priority of waiting jobs (higher starts first)
    archive        hide finished jobs from ls and watch (records are kept)
    rerun          start a new attempt of a finished job (it waits for admission like a new job)
    resolve        record what really happened to a lost/unknown job
    stats          usage: jobs, CPU-hours and wall-hours
    paths          where this installation keeps its man page, tldr page, agent skills and store
    doctor         check this machine and report the isolation tier
    watch          live monitor panel (also: plain `nodus` in a terminal)
    tick           run one admission pass (normally automatic)
    reindex        rebuild the index from the job files

options:
  -h, --help       show this help message and exit
  --version        show program's version number and exit
  --home HOME      store directory (default: $NODUS_HOME or ~/.local/state/nodus)
  --read-only      inspect only: nothing is admitted, launched, stopped or changed
                   ($NODUS_READ_ONLY=1)
  --no-logs        never open a job's output, e.g. for blinded experiments ($NODUS_NO_LOGS=1)
  --progress-only  read-only and no logs, and progress messages hidden: bars and counts only
                   ($NODUS_PROGRESS_ONLY=1)

Run `nodus <command> -h` for details. Docs: https://github.com/manuelblancovalentin/nodus
```

Commands: [`submit`](#nodus-submit), [`run`](#nodus-run), [`ls`](#nodus-ls), [`show`](#nodus-show), [`tree`](#nodus-tree), [`logs`](#nodus-logs), [`wait`](#nodus-wait), [`cancel`](#nodus-cancel), [`slots`](#nodus-slots), [`resource`](#nodus-resource), [`progress`](#nodus-progress), [`adopt`](#nodus-adopt), [`observations`](#nodus-observations), [`blinded`](#nodus-blinded), [`notify`](#nodus-notify), [`unobserve`](#nodus-unobserve), [`priority`](#nodus-priority), [`archive`](#nodus-archive), [`rerun`](#nodus-rerun), [`resolve`](#nodus-resolve), [`stats`](#nodus-stats), [`paths`](#nodus-paths), [`doctor`](#nodus-doctor), [`watch`](#nodus-watch), [`tick`](#nodus-tick), [`reindex`](#nodus-reindex).

## nodus submit

```text
usage: nodus submit [-h] [-p PROJECT] [-n NAME] [-s SCOPE] [-t TAG] [--when COND] [--after JOB]
                    [--after-any JOB] [--after-fail JOB] [--shell] [--time-limit DUR]
                    [--grace SEC] [--tier {auto,systemd,detached}] [--allow-daemons] [--cwd CWD]
                    [--max-parallel MAX_PARALLEL] [-P N] [--slots N] [--needs RES[=N]]
                    [--within-window] [--wait] [--json] [-q]
                    ...

submit a command or a flow; prints the job id

With no command, a flow (TOML or JSON) is read from stdin:  nodus submit < flow.toml

Conditions (--when) combine ok(JOB), failed(JOB), done(JOB), started(JOB), after("HH:MM"), before(...), with &&, ||, ^ (xor), ! and parentheses. JOB is an id (12), a name (prep), scope/name, flow/task, flow/task:0 or @project/scope/name; names mean the latest such job.

positional arguments:
  command               command and arguments (use -- before it)

options:
  -h, --help            show this help message and exit
  -p, --project PROJECT
                        project (default: $NODUS_PROJECT, git repo name, or 'default')
  -n, --name NAME       job name
  -s, --scope SCOPE     namespace inside the project, e.g. sweep or sweep/lr (job is then
                        @vision/sweep/NAME); bare names in conditions look here first
  -t, --tag TAG         tag (repeatable)
  --when COND           launch condition, e.g. 'ok(12) && (failed(13) || done(14))' (repeatable:
                        ANDed)
  --after JOB           start after JOB succeeds (= ok(JOB)); JOB is an id, name, scope/name,
                        flow/task or @project/name
  --after-any JOB       start after JOB ends either way
  --after-fail JOB      start only if JOB fails
  --shell               run the command line through /bin/sh -c
  --time-limit DUR      stop the job after DUR (90s, 15m, 2h, 1d)
  --grace SEC           seconds between SIGTERM and SIGKILL (default 30)
  --tier {auto,systemd,detached}
                        isolation tier (default: auto)
  --allow-daemons       do not kill processes the job leaves behind
  --cwd CWD             working directory (default: current)
  --max-parallel MAX_PARALLEL
                        flows: at most N tasks running at once
  -P, --priority N      admission order when slots are limited: higher first (default 0; flows:
                        every task)
  --slots N             slots this job takes from its pools while running (default 1; 0: never
                        waits for one)
  --needs RES[=N]       named resources the job needs, e.g. gpu=2 or vivado (repeatable; see
                        `nodus resource`)
  --within-window       start only if --time-limit fits before the needed resource's window closes
  --wait                wait and exit with the job's exit code
  --json                machine-readable output
  -q, --quiet
```

## nodus run

```text
usage: nodus run [-h] [-p PROJECT] [-n NAME] [-s SCOPE] [-t TAG] [--when COND] [--after JOB]
                 [--after-any JOB] [--after-fail JOB] [--shell] [--time-limit DUR] [--grace SEC]
                 [--tier {auto,systemd,detached}] [--allow-daemons] [--cwd CWD]
                 [--max-parallel MAX_PARALLEL] [-P N] [--slots N] [--needs RES[=N]]
                 [--within-window] [--wait] [--json] [-q]
                 ...

submit a command and wait for it (exit code is the job's)

With no command, a flow (TOML or JSON) is read from stdin:  nodus submit < flow.toml

Conditions (--when) combine ok(JOB), failed(JOB), done(JOB), started(JOB), after("HH:MM"), before(...), with &&, ||, ^ (xor), ! and parentheses. JOB is an id (12), a name (prep), scope/name, flow/task, flow/task:0 or @project/scope/name; names mean the latest such job.

positional arguments:
  command               command and arguments (use -- before it)

options:
  -h, --help            show this help message and exit
  -p, --project PROJECT
                        project (default: $NODUS_PROJECT, git repo name, or 'default')
  -n, --name NAME       job name
  -s, --scope SCOPE     namespace inside the project, e.g. sweep or sweep/lr (job is then
                        @vision/sweep/NAME); bare names in conditions look here first
  -t, --tag TAG         tag (repeatable)
  --when COND           launch condition, e.g. 'ok(12) && (failed(13) || done(14))' (repeatable:
                        ANDed)
  --after JOB           start after JOB succeeds (= ok(JOB)); JOB is an id, name, scope/name,
                        flow/task or @project/name
  --after-any JOB       start after JOB ends either way
  --after-fail JOB      start only if JOB fails
  --shell               run the command line through /bin/sh -c
  --time-limit DUR      stop the job after DUR (90s, 15m, 2h, 1d)
  --grace SEC           seconds between SIGTERM and SIGKILL (default 30)
  --tier {auto,systemd,detached}
                        isolation tier (default: auto)
  --allow-daemons       do not kill processes the job leaves behind
  --cwd CWD             working directory (default: current)
  --max-parallel MAX_PARALLEL
                        flows: at most N tasks running at once
  -P, --priority N      admission order when slots are limited: higher first (default 0; flows:
                        every task)
  --slots N             slots this job takes from its pools while running (default 1; 0: never
                        waits for one)
  --needs RES[=N]       named resources the job needs, e.g. gpu=2 or vivado (repeatable; see
                        `nodus resource`)
  --within-window       start only if --time-limit fits before the needed resource's window closes
  --wait                wait and exit with the job's exit code
  --json                machine-readable output
  -q, --quiet
```

## nodus ls

```text
usage: nodus ls [-h] [-p PROJECT] [-s STATE] [-t TAG] [--scope SCOPE] [-a] [--archived] [-n LIMIT]
                [--json]

options:
  -h, --help            show this help message and exit
  -p, --project PROJECT
  -s, --state STATE     comma-separated states, or 'active'
  -t, --tag TAG
  --scope SCOPE         only this scope and the scopes inside it
  -a, --all             include tasks of flows
  --archived            include archived jobs
  -n, --limit LIMIT
  --json
```

## nodus show

```text
usage: nodus show [-h] [--json] JOB

positional arguments:
  JOB         id, name, scope/name, flow/task, @project/name

options:
  -h, --help  show this help message and exit
  --json
```

## nodus tree

```text
usage: nodus tree [-h] [--no-conditions] JOB

positional arguments:
  JOB              id, name, scope/name, flow/task, @project/name

options:
  -h, --help       show this help message and exit
  --no-conditions  do not print multi-dependency conditions
```

## nodus logs

```text
usage: nodus logs [-h] [-f] [-n N] [--attempt ATTEMPT] JOB

positional arguments:
  JOB                id, name, scope/name, flow/task, @project/name

options:
  -h, --help         show this help message and exit
  -f, --follow
  -n, --lines N      only the last N lines
  --attempt ATTEMPT
```

## nodus wait

```text
usage: nodus wait [-h] [--timeout TIMEOUT] [--json] [-q] JOB [JOB ...]

positional arguments:
  JOB

options:
  -h, --help         show this help message and exit
  --timeout TIMEOUT
  --json
  -q, --quiet
```

## nodus cancel

```text
usage: nodus cancel [-h] JOB [JOB ...]

positional arguments:
  JOB

options:
  -h, --help  show this help message and exit
```

## nodus slots

```text
usage: nodus slots [-h] [-p PROJECT] [--json] [limit]

Show slot pools, or set a limit: `nodus slots 14` (store-wide), `nodus slots 4 -p vision` (one
project), `nodus slots off [-p P]` (remove). Each running job takes its --slots (default 1) from
every pool that applies to it. Limits only gate admission: running jobs are never stopped.

positional arguments:
  limit                 new limit (a number, or 'off')

options:
  -h, --help            show this help message and exit
  -p, --project PROJECT
                        the project's pool instead of the store-wide one
  --json
```

## nodus resource

```text
usage: nodus resource [-h] [--json] ACTION ...

List resources, or define them. A job asks with --needs NAME[=N]; it starts only when every
resource it needs has room and an open window. Resources belong to your store: their counts cover
your own jobs only, not other users' on the same machine.

positional arguments:
  ACTION
    ls        list resources (default)
    add       define a resource, or update one
    window    replace a resource's time windows
    rm        remove a resource definition

options:
  -h, --help  show this help message and exit
  --json
```

## nodus progress

```text
usage: nodus progress [-h] [-s STEP] [-m MESSAGE] [--steps NAME [NAME ...]] [--job JOB] [value]

Examples, from a job's script: nodus progress 0.42 | nodus progress 3/10 | nodus progress --steps
prep train eval | nodus progress 5/20 --step train -m 'epoch 5'. Same as appending to
$NODUS_PROGRESS, e.g. echo 'train 5/20' >> "$NODUS_PROGRESS".

positional arguments:
  value                 a fraction (0.42), a percentage (42%) or counts (3/10)

options:
  -h, --help            show this help message and exit
  -s, --step STEP       the milestone this is about; moving to another closes the current one
  -m, --message MESSAGE
                        a short note shown with the progress
  --steps NAME [NAME ...]
                        declare the milestones up front, in order
  --job JOB             report for this job instead of the one we are running in
```

## nodus adopt

```text
usage: nodus adopt [-h] [--scan [REGEX]] [--all] [--job JOB] [--external-id ID]
                   [--external-attempt ID] [-p PROJECT] [-n NAME] [-s SCOPE] [-t TAG]
                   [--completion-file FILE] [--completion-map FIELD=PATH,...] [--log FILE]
                   [--progress-from {tqdm}] [--progress-regex RE] [--progress-file FILE]
                   [--progress-format {json,jsonl}] [--progress-map FIELD=PATH,...]
                   [--tier {auto,systemd,detached}] [--dry-run] [--json]
                   [pid]

Observe a running process as a job: it shows in ls/show/the panel with its progress. Observation is kept apart from execution: nodus never signals, cancels, restarts, retries, schedules or changes it, it claims no slots or resources, other jobs cannot depend on it, and registering starts nothing (no admission). `unobserve` only stops watching. nodus cannot see the exit code of a process it did not start: a process that vanishes only ends the observation (unknown). Completion, failure, a checkpoint stop or a pending retry come from the owning system's completion record (--completion-file). A resumed run under a new PID is the next attempt of the same job: nodus adopt NEW_PID --job JOB, or the project's stable --external-id.

  nodus adopt --scan                       # your background processes nodus does not know
  nodus adopt 4242 -n train -p vision --completion-file runs/a/done.json --progress-from tqdm
  nodus adopt 4242 -p vision --external-id run-17 --external-attempt 1 \
        --progress-file run/state.json --progress-map done=epoch,total=epochs
  nodus adopt 5151 -p vision --external-id run-17 --external-attempt 2   # the resumed run

positional arguments:
  pid                   process to observe (one of yours)

options:
  -h, --help            show this help message and exit
  --scan [REGEX]        list your processes nodus does not know (optionally only commands matching
                        REGEX)
  --all                 --scan: every process, not just likely background work
  --job JOB             register the PID as the next attempt of this observed job
  --external-id ID      the project's own stable id for this logical job; a later PID with the
                        same id (in the same project) becomes its next attempt
  --external-attempt ID
                        the project's own id for this attempt (recorded; a duplicate is refused)
  -p, --project PROJECT
                        project (default: from the process's directory)
  -n, --name NAME       job name
  -s, --scope SCOPE     namespace inside the project
  -t, --tag TAG         tag (repeatable)
  --completion-file FILE
                        JSON record its owner writes: exit_code/returncode, or status
                        (completed/ok..., failed/error..., checkpoint/preempted/capped...,
                        retry/requeued...); must be newer than the process
  --completion-map FIELD=PATH,...
                        where exit_code, status and attempt_id are in that record, e.g.
                        status=result.state,attempt_id=run.attempt (with attempt_id, a record for
                        another attempt is ignored)
  --log FILE            the file it writes its output to (default: its stdout, if a file)
  --progress-from {tqdm}
                        read progress bars printed by tqdm in its log
  --progress-regex RE   read progress from its log: groups (?P<done>)/(?P<total>), (?P<pct>) or
                        (?P<frac>); optional (?P<step>) and (?P<message>)
  --progress-file FILE  a progress file it already writes: a JSON snapshot it rewrites, or JSONL
                        events
  --progress-format {json,jsonl}
                        default: from the extension (.jsonl: events)
  --progress-map FIELD=PATH,...
                        nodus field = dotted path in its records; fields: progress (0..1),
                        percent, done, total, step, message, steps. E.g.
                        done=state.epoch,total=config.epochs,step=phase
  --tier {auto,systemd,detached}
                        where the watcher runs (default: auto)
  --dry-run             show what would be recorded, observe nothing
  --json
```

## nodus observations

```text
usage: nodus observations [-h] [-p PROJECT] [--active] [--json]

options:
  -h, --help            show this help message and exit
  -p, --project PROJECT
  --active              only those still being watched
  --json
```

## nodus blinded

```text
usage: nodus blinded [-h] [-p PROJECT] [--json]

Shows only opaque ids, neutral liveness (not started / alive / not alive), timestamps, numeric
progress and resource use. Never names, commands, paths, environments, states, outcomes, evidence,
messages or logs. Reads only an allowlist of files, never the index or job output, and changes
nothing (no refresh, no admission, no writes).

options:
  -h, --help            show this help message and exit
  -p, --project PROJECT
  --json
```

## nodus notify

```text
usage: nodus notify [-h] [--all] [--blinded PROJECT] [--unblind PROJECT] [--json]
                    [{ls,on,off,status,ack}] [ids ...]

Local only: events are recorded in the store, nothing is sent anywhere. `observation.ended` means
an observed process is gone, not that its work completed;
`job.completed`/`job.failed`/`job.checkpoint`/`job.retry` come from its owner's record.

positional arguments:
  {ls,on,off,status,ack}
  ids                   ack: event ids or unique prefixes

options:
  -h, --help            show this help message and exit
  --all                 ls: include acknowledged
  --blinded PROJECT     on: this project's events carry only an opaque id and `activity.ended`
  --unblind PROJECT
  --json
```

## nodus unobserve

```text
usage: nodus unobserve [-h] JOB [JOB ...]

positional arguments:
  JOB

options:
  -h, --help  show this help message and exit
```

## nodus priority

```text
usage: nodus priority [-h] N JOB [JOB ...]

positional arguments:
  N
  JOB

options:
  -h, --help  show this help message and exit
```

## nodus archive

```text
usage: nodus archive [-h] [--undo] JOB [JOB ...]

positional arguments:
  JOB

options:
  -h, --help  show this help message and exit
  --undo      unarchive
```

## nodus rerun

```text
usage: nodus rerun [-h] [--ignore-condition] [--wait] JOB

Request a new attempt. It goes through admission like a new job (slots, flow max_parallel,
resources, priority, its condition) and runs with your current environment (the original one is
not kept; differences are recorded, see `nodus show`). Refused for unknown jobs (resolve them
first) and when the job's condition can no longer be met.

positional arguments:
  JOB                 id, name, scope/name, flow/task, @project/name

options:
  -h, --help          show this help message and exit
  --ignore-condition  run it even though its condition can no longer be met (recorded)
  --wait
```

## nodus resolve

```text
usage: nodus resolve [-h] --as {failed,succeeded} [--note NOTE] JOB

positional arguments:
  JOB                   id, name, scope/name, flow/task, @project/name

options:
  -h, --help            show this help message and exit
  --as {failed,succeeded}
  --note NOTE
```

## nodus stats

```text
usage: nodus stats [-h] [--by {project,flow,tag,day,state,name}] [-p PROJECT] [--since DUR]
                   [--json]

options:
  -h, --help            show this help message and exit
  --by {project,flow,tag,day,state,name}
  -p, --project PROJECT
  --since DUR           only jobs submitted in the last DUR (e.g. 7d)
  --json
```

## nodus paths

```text
usage: nodus paths [-h] [--json] [{python,package,man,tldr,skills,store}]

Print where this installation's files are: the interpreter, the package, the man page, the tldr page, the agent skills, and the store. Changes nothing.

positional arguments:
  {python,package,man,tldr,skills,store}
                        print only this path (for scripts)

options:
  -h, --help            show this help message and exit
  --json

Examples:
  man -l "$(nodus paths man)"
  cp -r "$(nodus paths skills)"/nodus-jobs ~/.claude/skills/
```

## nodus doctor

```text
usage: nodus doctor [-h] [--json]

options:
  -h, --help  show this help message and exit
  --json
```

## nodus watch

```text
usage: nodus watch [-h] [-p PROJECT] [-n SEC] [-a]

options:
  -h, --help            show this help message and exit
  -p, --project PROJECT
                        only this project
  -n, --interval SEC    refresh period (default 1)
  -a, --active          start showing active jobs only
```

## nodus tick

```text
usage: nodus tick [-h] [-q]

options:
  -h, --help   show this help message and exit
  -q, --quiet
```

## nodus reindex

```text
usage: nodus reindex [-h]

options:
  -h, --help  show this help message and exit
```
