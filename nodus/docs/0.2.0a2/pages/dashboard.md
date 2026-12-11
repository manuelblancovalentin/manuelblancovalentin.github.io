---
title: "The monitor panel"
nav_order: 4
permalink: "/nodus/docs/0.2.0a2/dashboard/"
nodus_version: "0.2.0a2"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a2/README.md#the-monitor-panel"]
generated: "tools/export_docs.py: edit the source, not this file"
---

Run `nodus` with no arguments in a terminal, or `nodus watch` (`-p PROJECT` to show one project,
`-a` to start with active jobs only). It works over SSH and inside tmux.

<p align="center">
  <img src="/nodus/docs/0.2.0a2/assets/watch.png" alt="The monitor panel" width="100%"/>
</p>

- **Jobs table (top).** A tree: projects, then scopes, then jobs, newest first. Flows contain their
  tasks, and a job that waits on another sits under it. Each row has its state (`queued` when it is
  ready but waiting for a slot), priority, a progress bar with its ETA (for jobs that
  [report progress](/nodus/docs/0.2.0a2/progress/#progress-and-milestones), and for every flow), runtime, live CPU%, memory and
  CPU time. Projects, scopes
  and flows show totals and state counts; the header shows slot usage.
- **Details (bottom left).** Progress with one bar per milestone (a flow: one per task), command, working directory, PID, attempt and tier, git commit, tags,
  live CPU and memory, why a job is queued, and its condition with each part marked as met or not.
- **Right-hand tabs.** `l` the live log with line numbers (`f` pauses following), `p` the process
  tree with per-process CPU and memory (for a flow: all its running tasks), `g` the dependency graph.

| Key | Action |
|---|---|
| `↑` `↓`, `enter`/`space` | move, fold or unfold a branch (`+`/`-`: all) |
| `l` `p` `g` | log, processes, graph |
| `k` | cancel the job, flow, or every active job under a project or scope (asks first) |
| `r` | rerun the selected finished job (it waits for admission like a new job) |
| `]` `[` | raise or lower the priority of a waiting job (or a flow's waiting tasks) |
| `d` | archive finished jobs (asks first; hidden, not deleted: `nodus archive --undo JOB`) |
| `a` | active jobs only / all jobs |
| `/`, `esc` | filter by id, name, command, project or state; clear |
| `t` | refresh and run admission now |
| `q` | quit |
