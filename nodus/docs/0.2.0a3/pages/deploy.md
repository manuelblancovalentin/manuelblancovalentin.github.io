---
title: "Managed multi-user servers"
nav_order: 3
permalink: "/nodus/docs/0.2.0a3/deploy/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/docs/deploy.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

This guide is for administrators who need more than one global installation
([install.md](/nodus/docs/0.2.0a3/install/#for-every-user-of-a-machine), profile 2):
- several versions installed side by side;
- nodus and every dependency fixed by hash, from a lock published with the release;
- installations that nothing upgrades behind the administrator's back;
- a default version that changes only when the administrator switches it, atomically;
- a rollback that is just another switch.

It uses pipx 1.20 or newer, `ln` and `mv`, and nothing else. There is no installation script to
maintain.

Whatever the layout, what users get is the same:
- one shared, read-only installation;
- for each user, a private store (`~/.local/state/nodus`, mode 0700) with their own jobs,
  observations, notifications and history.

There is no daemon, no shared database and no service to run. Every user's jobs run as that
user.

## The layout

```
/opt/pipx/venvs/nodus-0-2-0a3/          one environment per version, made by pipx, owned by root
/usr/local/bin/nodus-0.2.0a3            pipx's command for that version, always this one
/usr/local/bin/nodus                    -> /opt/pipx/venvs/nodus-0-2-0a3/bin/nodus    the default
/usr/local/share/man/man1/nodus.1       -> /opt/pipx/venvs/nodus-0-2-0a3/share/man/man1/nodus.1
```

pipx names the environment after the package and suffix, with dashes for dots (`nodus-0-2-0a3`),
and the command after the suffix as given (`nodus-0.2.0a3`). The two links without a version are
the administrator's: pipx doesn't manage them. Don't mix this layout with profile 2 (`pipx install
--global nodus` without a suffix) on the same machine: both would claim `/usr/local/bin/nodus`.

## The lock files

From 0.2.0a3, each release page has one lock per supported Python, for example
`pylock.nodus-0-2-0a3-py312.toml`, and a `PYLOCK-SHA256SUMS`. A lock ([PEP 751](https://peps.python.org/pep-0751/))
names nodus and each dependency with one wheel, its PyPI URL and its SHA-256 hash.

- **Why one per Python.** `pip lock` resolves for the interpreter that runs it, and a dependency
  can differ between versions (`tomli` exists only for 3.10). Each lock says which Python it is for
  in its name and in `requires-python`, which installers enforce: a 3.12 lock is refused by an
  environment on any other Python.
- **Platforms.** nodus and all its dependencies are pure-Python wheels, so a lock is the same on
  every Linux architecture (x86_64, aarch64).
- **Where they come from.** The release workflow makes them after PyPI serves the release, checks
  every wheel and hash against PyPI, installs from each with pipx (and checks that one wrong hash
  installs nothing), then attests them and attaches them to the release.
- **Keep the name.** pip and pipx recognize a lock by its name, `pylock.<name>.toml`. Renamed to
  anything else, it is read as an ordinary requirements file and rejected.

**Checking that a lock is genuine** before installing from it:

1. **It was made by nodus' release workflow** (needs the GitHub CLI):

   ```bash
   gh attestation verify pylock.nodus-0-2-0a3-py312.toml --repo manuelblancovalentin/nodus
   ```

   This checks a signature, recorded in a public transparency log, binding the file's hash to a
   run of `.github/workflows/release.yml` in that repository.
2. **It is the file the release lists**: compare `sha256sum pylock.nodus-0-2-0a3-py312.toml` with
   the release notes and `PYLOCK-SHA256SUMS`.
3. **It installs the released nodus**: its `nodus` entry's hash equals the wheel's line in the
   release's `SHA256SUMS`, which PyPI serves too.
4. **Independently of GitHub**, every wheel and hash in it is what PyPI serves for that version:

   ```bash
   git clone --depth 1 --branch v0.2.0a3 https://github.com/manuelblancovalentin/nodus
   python3 nodus/tools/release_check.py lock-verify pylock.nodus-0-2-0a3-py312.toml \
       --version 0.2.0a3 --pypi
   ```

   (`--sums SHA256SUMS` adds check 3.) The lock is short: reading it also works.

A lock fixes what is installed. It doesn't make the packages trustworthy in themselves; it makes
sure that the server gets exactly the files that were checked when the release was made.

## Installing a version

Run these as root. `PY` is an explicit interpreter, Python 3.10 or newer, and the lock must be the
one for its version.

```bash
V=0.2.0a3
PY=/usr/bin/python3.12
LOCK=pylock.nodus-${V//./-}-py312.toml      # downloaded and checked as above
umask 022
```

1. **Install it under its own name, from the lock, and pin it:**

   ```bash
   pipx install --global --python "$PY" --suffix="-$V" --lock "$LOCK" "nodus==$V"
   pipx pin --global "nodus-$V"
   ```

   A wrong hash stops the install, and nothing is left behind. The pin keeps `pipx upgrade-all`
   and `pipx reinstall-all` away from this version. It doesn't protect it from `pipx uninstall`.
2. **Check it before anyone uses it:**

   ```bash
   E=/opt/pipx/venvs/nodus-${V//./-}
   nodus-$V --version                            # nodus 0.2.0a3
   nodus-$V paths                                # interpreter, package, man, tldr and skills inside $E
   find "$E" -perm /022 -not -type l             # prints nothing
   ```

   Then, as an ordinary user: `nodus-$V doctor`.

Users can now try `nodus-0.2.0a3` while `nodus` is still the previous default.

## Switching the default atomically

Make the new link under a temporary name, then rename it over the old one. A rename is atomic, so
every user sees either the old version or the new one, never a missing `nodus`:

```bash
ln -sfn "$E/bin/nodus" /usr/local/bin/.nodus.new
mv -T /usr/local/bin/.nodus.new /usr/local/bin/nodus
ln -sfn "$E/share/man/man1/nodus.1" /usr/local/share/man/man1/.nodus.1.new
mv -T /usr/local/share/man/man1/.nodus.1.new /usr/local/share/man/man1/nodus.1
```

The link points at the environment's own `bin/nodus`, so `nodus` behaves exactly like
`nodus-$V`. To roll back, run the same commands with the previous version's environment.

pipx links a man page for the first suffixed version it installs, under the plain name
`nodus.1`, and leaves an existing link alone for later ones (it says so); the switch above takes
it over.

## Shared files

Each version's environment holds the tldr page and the agent skills (from 0.2.0a3). `nodus
paths` prints where they are, for whichever version a user runs:

```bash
nodus paths            # interpreter, package, man page, tldr page, skills, the user's store
```

## Upgrading while work exists

An upgrade doesn't stop anything. After the switch, the new version starts users' new commands,
and the old version keeps running what it already started. Both act on each user's store at the
same time.
[compatibility.md](/nodus/docs/0.2.0a3/compatibility/#several-versions-sharing-one-store) is the full contract.
For an administrator, it means:

- **Running jobs** keep their supervisor from the old version until they end: the supervisor
  runs the old environment's `python` with the old package. That is why an installed version is
  never modified, and is removed only when nothing uses it.
- **Admission is shared.**
  - When an old job ends, its supervisor runs an admission pass with the old version. That pass
    can start any waiting job, including one submitted with the new version, and the old
    version then supervises it.
  - From 0.2.0a3, a version never starts a job written with a newer job schema; it waits for a
    version that understands it. 0.2.0a2 has no such guard; it and 0.2.0a3 write the same job
    schema, so each may start the other's jobs.
  - Between versions with the same schema, either may start any waiting job.
- **Observers** (watchers of adopted processes) continue from the old version until the process
  ends or the user runs `nodus unobserve`. They only read `/proc` and write the observation's
  records.
- **Open panels and long waits** (`nodus watch`, `nodus wait`) keep running the old version until
  the user restarts them.
- **Python scripts** that `import nodus` use whatever nodus their own environment has. The global
  installation doesn't affect them. They share the user's store, so the same rules apply.
- **A release that changes the store schema** locks older versions out of a store once it has
  migrated it. That includes the admission passes of jobs the older version still runs. Announce
  such an upgrade, and let users finish their work and back up their stores first
  ([install.md](/nodus/docs/0.2.0a3/install/#upgrading)). No 0.2 release so far has changed it.

## Removing an old version

Remove a version only when no process uses it. That covers supervisors, watchers, admission
passes, open panels and `nodus wait`, for every user, in both tiers (a systemd-tier supervisor is
an ordinary process of the user's systemd manager):

```bash
OLD=0.2.0a3
pgrep -af "/opt/pipx/venvs/nodus-${OLD//./-}/"     # must print nothing
pipx uninstall --global "nodus-$OLD"
```

A version that is still the default, or that some user scripts call as `nodus-$OLD`, should stay.
pipx removes the `nodus.1` man page link only if it still points into the version being removed,
so after a switch, removing the old version leaves the default's man page alone. pipx never
touches `/usr/local/bin/nodus`: uninstalling the version it points to would leave it dangling.

## Without pipx 1.20

pipx before 1.20 has no `--lock`. The same layout can be made with the standard library and pip
26.1 or newer, which installs from a lock:

```bash
python3.12 -m venv "/opt/nodus/$V"
"/opt/nodus/$V/bin/pip" install "pip>=26.1"                      # a lock needs pip 26.1 or newer
"/opt/nodus/$V/bin/pip" install --no-deps -r "$LOCK"             # nodus and its dependencies, by hash
chmod -R go-w "/opt/nodus/$V"
```

Then link `/opt/nodus/$V/bin/nodus` as above. Unlike pipx, this leaves the environment's own pip
in it; never put its `bin/` on anyone's PATH.

## What this layout does not change

It edits no shell startup file, login policy, linger setting or systemd configuration, and it
installs no service. Whether jobs survive a logout depends on each user's linger setting (in tier
B, also on the login manager's `KillUserProcesses`); `nodus doctor` reports both.

## Checklist

- [ ] The lock passed `gh attestation verify` and matches the release's `PYLOCK-SHA256SUMS`.
- [ ] `find /opt/pipx/venvs/nodus-<version> -perm /022 -not -type l` prints nothing, and the
      files are root's.
- [ ] `type -a nodus`, as an ordinary user: `/usr/local/bin/nodus` comes first, or the user knows
      why a personal install comes first.
- [ ] `nodus doctor`, as an ordinary user: the tier, linger and store are as expected.
- [ ] Users' homes on NFS: the index then lives in `/var/tmp/nodus-<uid>/`, which must be on a
      local disk. nodus refuses that directory if another user could control it.
- [ ] Old versions are removed only when `pgrep -af /opt/pipx/venvs/nodus-<version>/` is empty.
