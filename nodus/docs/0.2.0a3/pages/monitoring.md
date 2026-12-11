---
title: "Read-only and blinded monitoring"
nav_order: 13
permalink: "/nodus/docs/0.2.0a3/monitoring/"
nodus_version: "0.2.0a3"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a3/README.md#read-only-and-blinded-monitoring"]
generated: "tools/export_docs.py: edit the source, not this file"
---

Ordinary inspection (`ls`, `show`, `tree`, `stats`, `wait`, the panel) also runs admission, so it
keeps jobs moving. For inspection that cannot affect execution:

```bash
nodus --read-only watch          # or NODUS_READ_ONLY=1: nothing is admitted, launched, stopped or changed
nodus --no-logs watch            # or NODUS_NO_LOGS=1: no job's output is ever opened
nodus --progress-only watch      # both, and progress messages hidden: bars, counts and milestone names only
```

- **Read-only** refuses `submit`, `cancel`, `rerun`, `priority`, `archive`, `resolve`, `tick`, and
  slot or resource changes (exit code 2); the panel's action keys do nothing. States are still
  computed from the records and from `/proc`, which is read-only too. The SQLite index (a cache
  rebuilt from the files) is still updated.
- **No logs** is for blinded experiments: `nodus logs` refuses, and the panel's log tab never
  opens the file, including on its automatic refreshes. States, exit codes and evidence are still
  shown.
- **Progress only** also hides progress messages (free text, which can carry results). It does
  **not** hide commands and their arguments, job, flow, step and milestone names, tags, working
  directories, states, exit codes, evidence lines (which can quote the output of a success check),
  timings or resource usage. Keep outcome-bearing information out of those for a blinded run.
- Both read-only modes also refuse writing progress (`nodus progress`, `nodus.progress()`,
  `steps()`, `track()`), so a monitor started with them cannot append records by mistake.

### The blinded view

For a blinded audience, use `nodus blinded -p PROJECT` instead. It is an allowlist view: opaque
ids, `not started`/`alive`/`not alive`, timestamps, numeric progress and resource use. It reads
only allowlisted files and changes nothing. See
[docs/observation.md](/nodus/docs/0.2.0a3/observation/#the-blinded-view).
