---
title: "Troubleshooting and known limitations"
nav_order: 20
permalink: "/nodus/docs/0.2.0a3/troubleshooting/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/docs/troubleshooting.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

Start with `nodus doctor`. It reports:
- the isolation tier, and why;
- linger and login-manager settings;
- the store, its schema, and who created it;
- every `nodus` on your PATH, with a warning when the first one isn't this installation;
- legacy 0.1.x data in `~/.nodus`, which is reported but never touched;
- active jobs.

## Common problems

| Symptom | Likely cause | What to do |
|---|---|---|
| `nodus: command not found` after `pip install nodus` | you installed the legacy 0.1.1, which has no `nodus` command | install a 0.2 version explicitly: see the release phases in [install.md](/nodus/docs/0.2.0a3/install/) |
| `nodus --version` shows an older 0.2 | another installation is first on PATH | `type -a nodus`, then `nodus doctor` |
| Jobs die when you log out | linger is off. In tier A (the usual case) your user manager stops after your last session, with every job in it; `KillUserProcesses=no` does not prevent that | `nodus doctor` says which tier and whether linger is on. Run `loginctl enable-linger`; if it is refused, ask an administrator |
| A job stays `waiting` | its condition isn't met, or it is queued for a slot or resource | `nodus show JOB` gives the condition, each part marked met or not, and the reason it is queued |
| A job is `lost` | the machine rebooted, or its supervisor was killed, and no exit record exists | check its outputs, then `nodus resolve JOB --as succeeded\|failed --note "..."`, or rerun it |
| A job is `running_unsupervised` | its supervisor died but the job lives on | let it finish, or `nodus cancel JOB`, which stops it safely |
| A job is `unknown` | nodus can't establish what happened (an observed process ended without a completion record, say) | check the outputs, then `nodus resolve`. `unknown` jobs can't be rerun until resolved |
| `rerun` is refused | its condition can no longer hold, the job is `unknown`, or it is observed | the message says which. Rerun the dependency first, or use `--ignore-condition` |
| `adopt` is refused | the PID isn't yours, is a zombie, is already observed or run by nodus, or ended | the message says which. `nodus adopt --scan` lists candidates |
| `--after` an observed job is refused | observed jobs are never dependencies | submit the follow-up once the outcome is known |
| `StoreVersionError` | the store was written by a newer nodus | use that version, or restore a backup: see [install.md](/nodus/docs/0.2.0a3/install/#rolling-back) |
| `UnsupportedPlatformError` | not Linux | nodus runs on Linux only |
| The panel looks garbled | the terminal lacks colours or Unicode | use a UTF-8 locale and a 256-colour terminal. Plain `nodus ls` works everywhere |

When reporting a bug, include `nodus --version`, `nodus doctor` and `nodus show JOB` (see
[CONTRIBUTING.md](https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/CONTRIBUTING.md)). Remove private paths and names first.

## Known limitations

- **Tier B (no systemd user manager):**
  - descendants that leave the job's session can only be found while its supervisor lives;
  - CPU used by children that a `SIGCHLD=SIG_IGN` parent reaps automatically is not counted.
- **Slots and resources are counted, not measured.** nodus doesn't check that a job uses only the
  GPUs it was given, or how much CPU it takes.
- **One user, one machine.** Resources are per store; there is no coordination between users or
  hosts yet.
- **Time windows use local time.** A window that crosses a daylight-saving change is computed on
  wall-clock times.
- **Flows can't be rerun as a whole yet.** Rerun individual tasks.
- **No automatic retries.**
- **Observed processes:**
  - their exit code is never visible to nodus;
  - observation is local to the host and ends at a reboot;
  - CPU and memory are sampled every 2 s and marked partial.
- **Blinding is a display guarantee, not access control.** Anyone with the store owner's file
  access can read everything.
- **Notifications** are recorded in the store only. For jobs nodus runs, they are recorded when a
  command next looks at the job.
- **Scale.** `ls` and admission re-evaluate every non-terminal job. That is fine for thousands, and
  untested beyond.
- **Platforms.** Linux only. WSL 2 is untested.
