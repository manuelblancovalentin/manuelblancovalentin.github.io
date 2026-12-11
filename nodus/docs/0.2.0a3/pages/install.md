---
title: "Install, upgrade, roll back"
nav_order: 2
permalink: "/nodus/docs/0.2.0a3/install/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/docs/install.md"]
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
> Always name the version: `pipx install "nodus==0.2.0a3"`.

## Which command to use

| You want | How you install 0.2 |
|---|---|
| **The current release** (0.2.0a3, a pre-release on PyPI) | `pipx install "nodus==0.2.0a3"`, `uv tool install "nodus==0.2.0a3"`, or `pip install "nodus==0.2.0a3"`. An exact `==` pin of a pre-release needs no `--pre` flag. Avoid `pip install --pre nodus` in shared instructions: it follows whatever pre-release is newest. |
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
- **For jobs that outlive your login: linger.** On a machine with a systemd user manager (tier A,
  the usual case), each job is a unit of your user manager, which systemd stops, with every job in
  it, when your last session ends, unless linger is on. `KillUserProcesses=no` does not change that:
  it only spares processes left in a login session, which is what tier B jobs are. Check with
  `nodus doctor`, and turn linger on with `loginctl enable-linger`: systemd's default policy lets
  each user do it for themselves; if it is refused, ask an administrator. nodus never changes
  this, or any other machine setting. It does not edit shell startup files and installs no
  services or timers.

Python versions checked by CI on every change (unit and integration tests), and by the release
distribution check (`tools/check_dist.py`, installing the built wheel and sdist): 3.10 to 3.14.

## Choosing how to install

| You want | Install with |
|---|---|
| the `nodus` command (recommended) | `pipx install "nodus==0.2.0a3"` |
| the same, if you use uv | `uv tool install "nodus==0.2.0a3"` |
| `import nodus` in your own scripts | `pip install "nodus==0.2.0a3"` inside that project's virtual environment |

Then check:

```bash
nodus --version     # nodus 0.2.0a3
nodus doctor        # tier, linger, store, schema, which `nodus` is first on PATH
type -a nodus       # every nodus on PATH, in order
```

### Three installation profiles

| Profile | For | Install | Upgrade, or roll back |
|---|---|---|---|
| **1. Personal** | one user, their own account | `pipx install "nodus==0.2.0a3"` | `pipx install --force "nodus==<version>"` |
| **2. Global** | every user of a machine, one version at a time | `sudo pipx install --global "nodus==0.2.0a3"` ([below](#profile-2-one-global-installation)) | `sudo pipx install --global --force "nodus==<version>"` |
| **3. Managed** | servers with an administrator: versions side by side, dependencies locked by hash, pinned, and switched on deliberately | `pipx install --global --suffix --lock`, `pipx pin`, then a link ([deploy.md](/nodus/docs/0.2.0a3/deploy/)) | install the new version beside the old one, switch the link; rolling back is switching it back |

All three use only pipx (and, for profile 3, `ln` and `mv`). nodus has no self-updating command:
upgrades and rollbacks are package-manager operations, so they stay visible to whoever manages the
machine. Each profile's upgrade is safe with work in progress under the conditions of
[Upgrading](#upgrading).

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
  V=0.2.0a3
  python3 -m venv ~/opt/nodus/$V
  ~/opt/nodus/$V/bin/pip install "nodus==$V"
  ln -sfn ~/opt/nodus/$V/bin/nodus ~/.local/bin/nodus   # the version you use; switch it to upgrade or roll back
  ```

  Old versions stay installed until you delete them, which makes rollback a single `ln`.

## For every user of a machine

An administrator can install nodus once for all users. The software is shared and read-only. Each
user keeps their own private store (`~/.local/state/nodus`, mode 0700), with their own jobs,
observations, notifications and history. There is no shared database and no daemon, and each
user's jobs run as that user. Users need no pip, pipx or sudo.

### Profile 2: one global installation

pipx 1.5 or newer installs an application for all users with `--global`:

```bash
pipx --version                                  # 1.5 or newer (older pipx has no --global)
sudo pipx install --global "nodus==0.2.0a3"
nodus --version                                 # as any user: nodus 0.2.0a3
```

This creates:
- the environment `/opt/pipx/venvs/nodus/`, owned by root;
- the command `/usr/local/bin/nodus`, a link to that environment's `bin/nodus`;
- the man page `/usr/local/share/man/man1/nodus.1`.

Only the command is linked. The environment's `python` and `pip` stay off everyone's PATH.

**Check these first:**
- **The interpreter.** pipx builds the environment with its own Python. That must be 3.10 or
  newer; otherwise name one: `sudo pipx install --global --python /usr/bin/python3.12 "nodus==0.2.0a3"`.
- **`sudo` must find a system pipx** (a distribution package, for example). A pipx in your own
  `~/.local/bin` isn't on root's PATH, and shouldn't be used for this.
- **Root's umask.** If it is stricter than 022, the environment is unreadable for other users.
  Use `sudo sh -c 'umask 022; pipx install --global "nodus==0.2.0a3"'`, then confirm that
  `find /opt/pipx/venvs/nodus ! -perm -o+r` prints nothing.
- **A personal nodus earlier on a user's PATH** (`~/.local/bin/nodus`) wins over the global one.
  `nodus doctor` warns about it, and `type -a nodus` lists both.

**With pipx older than 1.5** (Ubuntu 24.04 ships 1.4.3), which has no `--global`, give pipx the
same locations through its environment variables:

```bash
sudo env PIPX_HOME=/opt/pipx PIPX_BIN_DIR=/usr/local/bin PIPX_MAN_DIR=/usr/local/share/man \
  pipx install "nodus==0.2.0a3"
```

Every later pipx command for this installation (`upgrade`, `install --force`, `uninstall`,
`list`) needs the same three variables. Without them, pipx acts on root's own `~/.local` instead.
`sudo env ...` sets them for that command only, whatever `sudo`'s environment policy. The result
is the same layout as `--global`; upgrade it to pipx 1.5 or newer when the distribution does.

**Verifying the published file (optional).** A pinned install doesn't check the wheel's hash.
To install exactly the file the release lists in `SHA256SUMS`:

```bash
python3 -m pip download --no-deps --only-binary :all: -d /tmp/nodus-dl "nodus==0.2.0a3"
sha256sum /tmp/nodus-dl/nodus-0.2.0a3-py3-none-any.whl   # compare with the release's SHA256SUMS
sudo pipx install --global /tmp/nodus-dl/nodus-0.2.0a3-py3-none-any.whl
```

Dependencies (Textual; `tomli` on 3.10) still come from PyPI at install time.

**Upgrading and rolling back.** Name the version:

```bash
sudo pipx install --global --force "nodus==<version>"
```

Use the same command with the older version to roll back.

`pipx upgrade --global nodus` doesn't help with pre-releases. It drops the version pin and
selects only final releases, so it never moves from one alpha to the next. It doesn't downgrade
to the legacy 0.1.1 either.

A `--force` reinstall replaces the environment in place, under any jobs that are running:
- Their supervisors already loaded their code, so they finish and record their outcome normally.
  Checked on both tiers by reinstalling under running jobs: one job's exit 3 was recorded as
  `failed`, the other job `succeeded`, and a job submitted afterwards ran.
- A `nodus` command started during the few seconds of the reinstall can fail. Running it again
  then works.
- If a release changes the store schema (its notes say so), users' stores need the steps in
  [Upgrading](#upgrading). In that case use the side-by-side layout below, so each user moves when
  their jobs allow.

**Removal:** `sudo pipx uninstall --global nodus`. Users' stores are left as they are.

### Profile 3: managed, versioned, locked installations

For servers where an administrator decides when a version becomes everyone's default
([deploy.md](/nodus/docs/0.2.0a3/deploy/) is the full guide). With pipx 1.20 or newer:

```bash
sudo pipx install --global --python /usr/bin/python3.12 --suffix=-0.2.0a3 \
    --lock pylock.nodus-0-2-0a3-py312.toml "nodus==0.2.0a3"
sudo pipx pin --global nodus-0.2.0a3
# make it the default: an atomic link switch (deploy.md)
```

- **Each version has its own environment** (`/opt/pipx/venvs/nodus-0-2-0a3`) and command
  (`nodus-0.2.0a3`). Running work keeps the version that started it.
- **The lock** (from 0.2.0a3, a file on the release page, one per Python version) fixes nodus and
  every dependency to one wheel and its SHA-256 hash. A wrong hash installs nothing.
  [deploy.md](/nodus/docs/0.2.0a3/deploy/#the-lock-files) says how to check that the lock itself is genuine.
- **The pin** keeps `pipx upgrade-all` and `pipx reinstall-all` away from it. It doesn't prevent
  `pipx uninstall`.
- **`nodus`, for everyone, is a link you switch**, from one version's environment to another's.

The repository's `tools/install_system_wide.sh` (0.2.0a2) is retired: pipx now covers what it did,
and locks the dependencies, which the script did not.

None of the profiles changes shell startup files, login policy or linger. Whether jobs survive
logout is a per-user setting that `nodus doctor` reports.

### Man page, tldr page and agent skills

The package installs three kinds of reference files next to the command (from 0.2.0a3), under its
environment's `share/` directory:
- the man page, `share/man/man1/nodus.1`;
- the tldr page, `share/nodus/tldr/nodus.md`;
- the agent skills, `share/nodus/skills/<name>/SKILL.md`.

pipx links the man page into its man directory, so `man nodus` works. For everything else,
`nodus paths` prints where this installation put it. It works for any installer, and for a
global installation as for a personal one:

```bash
nodus paths                                          # interpreter, package, man, tldr, skills, store
man -l "$(nodus paths man)"                          # when `man nodus` finds nothing
cp -r "$(nodus paths skills)"/nodus-jobs ~/.claude/skills/   # give an agent a skill
```

## Upgrading

Several installations can act on one store at the same time during an upgrade:
- running jobs and observations keep the installation that started them;
- waiting jobs are started by whichever version runs the next admission pass.

[compatibility.md](/nodus/docs/0.2.0a3/compatibility/#several-versions-sharing-one-store) says what is promised.
In short:
- **Within the same store schema**, an upgrade with work in progress is supported, as long as
  the old installation stays in place until its jobs end.
- **When a release changes the schema** (its changelog says so), follow the sequence below. It
  is also the safest choice whenever in doubt.

`nodus doctor` lists active jobs. The safe sequence:

1. **Wait until nothing is active.** `nodus doctor` should not report "active jobs", and
   `nodus ls` should show no running or waiting jobs. Otherwise cancel or let them finish.
2. **Back up the store**:

   ```bash
   tar -C ~/.local/state -czf ~/nodus-store-$(date +%F).tar.gz nodus   # or your $NODUS_HOME
   ```

   The store holds job records, logs and the SQLite index. The index can be rebuilt
   (`nodus reindex`), but backing up the whole directory is simplest. Logs can be large: check
   with `du -sh ~/.local/state/nodus`.
3. **Install the new version.** Use a new directory (see above) or
   `pipx install --force "nodus==<new version>"`.
4. **Check compatibility**:
   - `nodus --version`;
   - `nodus doctor`: its "store schema" line shows the store's schema and the newest schema this
     nodus reads;
   - `nodus ls -a`: your history is still there.

A nodus that finds a store written by a **newer** schema refuses to use it, and changes nothing.
It names the version that wrote it. It never guesses. Every 0.2 alpha so far uses store schema 1.

## Rolling back

1. Make sure nothing is active (as above).
2. Switch back to the previous installation: point the link at the old version, or reinstall it
   with `pipx install --force "nodus==<old version>"`.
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
