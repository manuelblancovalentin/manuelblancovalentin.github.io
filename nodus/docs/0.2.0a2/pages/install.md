---
title: "Install, upgrade, roll back"
nav_order: 2
permalink: "/nodus/docs/0.2.0a2/install/"
nodus_version: "0.2.0a2"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a2/docs/install.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

This page covers:
- what nodus needs;
- where to install it so it stays put;
- how to upgrade without disturbing running work, and how to undo an upgrade;
- how to tell this nodus (0.2) from the unrelated legacy 0.1.x.

> **An unpinned install gives you the legacy 0.1.1.** While nodus 0.2 is only available as a
> pre-release (alpha, beta, RC), `pip install nodus`, `pipx install nodus` and `uv tool install
> nodus` all select the unrelated legacy 0.1.1 (see [Legacy nodus 0.1.x](#legacy-nodus-01x)).
> Always name the version: `pipx install "nodus==0.2.0a2"`.

## Which command to use

| You want | How you install 0.2 |
|---|---|
| **The current release** (0.2.0a2, a pre-release on PyPI) | `pipx install "nodus==0.2.0a2"`, `uv tool install "nodus==0.2.0a2"`, or `pip install "nodus==0.2.0a2"`. An exact `==` pin of a pre-release needs no `--pre` flag. Avoid `pip install --pre nodus` in shared instructions: it follows whatever pre-release is newest. |
| **Unreleased work** from `main` | from GitHub, pinned to a full 40-character commit hash, never a branch name: `pipx install "git+https://github.com/manuelblancovalentin/nodus@<COMMIT>"` |
| **A TestPyPI rehearsal** (maintainer check only) | `python -m venv /tmp/t && /tmp/t/bin/pip install --index-url https://test.pypi.org/simple/ --no-deps nodus==<version>`, then `/tmp/t/bin/pip install textual` (plus `tomli` on 3.10) from PyPI. `--no-deps` keeps any dependency from coming from TestPyPI, where anyone can upload. |
| **The stable 0.2.0** (future) | `pipx install nodus` will select it. Environments that need the legacy 0.1.1 must pin `nodus==0.1.1` before then. |

Each ends with the same check: `nodus --version` prints the version you named, and
`nodus doctor` reports your tier and store.

## Requirements

- **Linux**, with `/proc` mounted. nodus refuses to run elsewhere (macOS, Windows, the BSDs), and
  it refuses before it creates or changes anything. `nodus --version` and `nodus doctor` still
  work there, and doctor says why. WSL 2 runs a Linux kernel but is untested.
- **Python 3.10 or newer** for nodus itself. Your jobs can use any interpreter (see
  [Jobs and environments](#jobs-and-environments)).
- **Optional, for isolation tier A:** a systemd user manager and cgroup v2. Each job then runs in
  its own user unit, with exact CPU and memory accounting. Without them, nodus uses tier B (a
  detached supervisor). `nodus doctor` says which tier you get and why.
- **Optional, for jobs that outlive your login:** *linger* (`loginctl enable-linger`), or a
  `KillUserProcesses=no` login manager. nodus never changes these, or any other machine setting.
  It does not edit shell startup files and installs no services or timers. `doctor` reports the
  settings and what to ask an administrator for.

Python versions checked by CI on every change (unit and integration tests), and by the release
distribution check (`tools/check_dist.py`, installing the built wheel and sdist): 3.10 to 3.14.

## Choosing how to install

| You want | Install with |
|---|---|
| the `nodus` command (recommended) | `pipx install "nodus==0.2.0a2"` |
| the same, if you use uv | `uv tool install "nodus==0.2.0a2"` |
| `import nodus` in your own scripts | `pip install "nodus==0.2.0a2"` inside that project's virtual environment |

Then check:

```bash
nodus --version     # nodus 0.2.0a2
nodus doctor        # tier, linger, store, schema, which `nodus` is first on PATH
type -a nodus       # every nodus on PATH, in order
```

- **pipx** and **uv tool** each give nodus a private environment. Your scientific environments
  (conda, venvs) keep their own package versions, and the `nodus` command works from any of them.
  pipx also links the man page (`man nodus`). With uv tool, the man page stays inside the tool
  environment: `man -l "$(uv tool dir)/nodus/share/man/man1/nodus.1"`.
- A **pip install in a project environment** is needed only to `import nodus` from that
  project's Python. It can sit next to a pipx install: both use the same store
  (`~/.local/state/nodus`), so **install the same version in both**.

## Jobs and environments

A job runs with the environment of the shell that submitted it:
- variables, `PATH`, an activated venv or conda environment, and the current directory (or
  `--cwd`);
- `python` in a job is whichever `python` that `PATH` finds, not the interpreter nodus runs on;
- nodus' own package is not importable by jobs unless their environment has it.

A rerun uses the environment of whoever requests it, and `nodus show` records how it differs.
The release check verifies this: a pipx-installed nodus submits a job from another virtual
environment, and the job sees that environment's interpreter, packages and variables.

## Where to install: keep it durable

Every running job depends on the installation that started it:
- its supervisor runs that installation's interpreter;
- when the job ends, the supervisor uses the same interpreter and package to admit the next
  waiting jobs.

Removing or replacing an installation under active work can therefore leave queued jobs waiting
until the next `nodus` command. So:

- **Install somewhere permanent.** pipx's default locations (`~/.local/share/pipx`, with the
  command in `~/.local/bin`) are fine. Don't use a temporary directory, a scratch filesystem that
  gets purged, or a conda environment you might delete.
- **On a shared server you don't administer, prefer one directory per version:**

  ```bash
  V=0.2.0a2
  python3 -m venv ~/opt/nodus/$V
  ~/opt/nodus/$V/bin/pip install "nodus==$V"
  ln -sfn ~/opt/nodus/$V/bin/nodus ~/.local/bin/nodus   # the version you use; switch it to upgrade or roll back
  ```

  Old versions stay installed until you delete them, which makes rollback a single `ln`.

## Upgrading

**Don't upgrade in place while jobs are running or waiting.** Waiting jobs count too: whichever
nodus runs the next admission pass is the one that starts them. `nodus doctor` lists active
jobs. The safe sequence:

1. **Wait until nothing is active.** `nodus doctor` should not report "active jobs", and
   `nodus ls` should show no running or waiting jobs. Otherwise cancel or let them finish.
2. **Back up the store**:

   ```bash
   tar -C ~/.local/state -czf ~/nodus-store-$(date +%F).tar.gz nodus   # or your $NODUS_HOME
   ```

   The store holds job records, logs and the SQLite index. The index can be rebuilt
   (`nodus reindex`), but backing up the whole directory is simplest. Logs can be large: check
   with `du -sh ~/.local/state/nodus`.
3. **Install the new version.** Use a new directory (see above) or `pipx install --force` with the
   new commit.
4. **Check compatibility**:
   - `nodus --version`;
   - `nodus doctor`: its "store schema" line shows the store's schema and the newest schema this
     nodus reads;
   - `nodus ls -a`: your history is still there.

A nodus that finds a store written by a **newer** schema refuses to use it, and changes nothing.
It names the version that wrote it. It never guesses. Every 0.2 alpha so far uses store schema 1.

## Rolling back

1. Make sure nothing is active (as above).
2. Switch back to the previous installation: point the link at the old version, or reinstall the
   old commit with `pipx install --force`.
3. If the newer version changed the store schema (`nodus doctor` said so after the upgrade), the
   older nodus refuses that store. Restore the backup you made before upgrading:

   ```bash
   mv ~/.local/state/nodus ~/.local/state/nodus.newer   # keep it; don't delete
   tar -C ~/.local/state -xzf ~/nodus-store-YYYY-MM-DD.tar.gz
   ```

   Jobs recorded after the backup exist only in `nodus.newer`.
4. Check with `nodus --version`, `nodus doctor` and `nodus ls -a`.

The release check (`tools/check_dist.py --previous-wheel`) tests both directions, with a store
carried over and restored from a backup.

## Legacy nodus 0.1.x

nodus 0.1.x (2024, last release 0.1.1, tag `legacy-0.1.1`) is a different program under the same
name. Its Python API is `NodusSession`/`NodusDB`, it has a curses UI, and it keeps its data in
`~/.nodus/`. nodus 0.2 is **incompatible** with it:
- it shares no commands, API or storage;
- it never reads, migrates or changes `~/.nodus/` (`nodus doctor` points the directory out);
- legacy jobs stay in the legacy tool.

**Finding the legacy package:**
- 0.1.x installs **no `nodus` command**. It runs as `python -m nodus`. Any `nodus` executable on
  PATH is therefore 0.2 or later.
- In a given environment, `python -m pip show nodus` gives the version. With conda:
  `conda run -n ENV python -m pip show nodus`.
- `python -c "import nodus"`: the legacy package prints a banner and creates `~/.nodus`. It
  reports `nodus.__version__ == "0.1.0"` even when 0.1.1 is installed. nodus 0.2 prints nothing.
- `nodus doctor` lists every `nodus` on PATH and marks the one that is running.

**Side by side** (recommended while legacy scripts still exist): leave 0.1.1 in the environment
where those scripts run, and pin it there (`nodus==0.1.1` in that environment's requirements).
Then install 0.2 with pipx or uv tool, which keep it in a separate environment. Both work, with
separate data.

**Clean upgrade of an environment:** `pip install` 0.2 into it. pip uninstalls 0.1.1 and removes
its modules, and `~/.nodus/` stays as it was. Scripts using the legacy API stop working in that
environment.

**Rollback:** `pip install nodus==0.1.1` in that environment. Its `~/.nodus/` data and the 0.2
store are both kept.

The release check (`tools/check_dist.py --legacy-wheel`) runs these three paths against a
disposable legacy installation and data directory.

**Once a stable 0.2 is on PyPI** (phase 4), `pip install -U nodus` in an environment that relies
on 0.1.x will replace it. An exact pre-release pin (phase 3) or `pip install -U --pre nodus` does
so already. Pin `nodus==0.1.1` there beforehand.
