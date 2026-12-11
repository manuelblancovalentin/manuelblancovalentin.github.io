---
title: "How nodus compares"
nav_order: 18
permalink: "/nodus/docs/0.2.0a2/comparison/"
nodus_version: "0.2.0a2"
source: ["https://github.com/manuelblancovalentin/nodus/blob/v0.2.0a2/docs/comparison.md"]
generated: "tools/export_docs.py: edit the source, not this file"
---

Many good tools overlap with parts of nodus. This page says where each fits, so you can choose.
It reflects the tools as of December 2026: check their own documentation for current details.

| If you need | Consider | How nodus differs |
|---|---|---|
| A queue of shell commands, with parallel limits and a daemon | [Pueue](https://github.com/Nukesor/pueue) | nodus has no daemon, supervises the whole process tree (cgroup with tier A), records CPU per attempt, reports outcomes only from evidence, and has a Python API and conditions over other jobs' outcomes. Pueue is mature and has a polished CLI. |
| A minimal queue with no setup | task-spooler (`tsp`), [nq](https://github.com/leahneukirchen/nq) | nodus adds dependencies, named resources, accounting, history and a dashboard, at the cost of a Python install. |
| Many short commands in parallel, right now | [GNU Parallel](https://www.gnu.org/software/parallel/) | nodus is for long jobs you come back to later, with a persistent record. GNU Parallel is better for fanning out thousands of short tasks in one go. |
| A cluster shared by many users | [Slurm](https://slurm.schedmd.com/), [HyperQueue](https://github.com/It4innovations/hyperqueue) | nodus manages one user's jobs on one machine and needs no administrator. Slurm needs one to install it. HyperQueue runs without root and scales across nodes. |
| A reproducible pipeline defined by its data | [Snakemake](https://snakemake.github.io/), [Nextflow](https://www.nextflow.io/) | Those define what to compute from inputs and outputs. nodus runs and remembers commands across campaigns, and can run a workflow engine's invocation as one of its jobs. |
| A long-running service | systemd user units, supervisord | nodus uses systemd user units underneath (tier A), adding batch semantics: queues, dependencies, attempts and accounting. |
| Seeing what is running right now | htop, btop, `systemd-cgtop` | nodus attributes processes and CPU to jobs, and keeps the history after they end. |
| Metrics and artefacts of ML runs | MLflow, Weights & Biases | Experiment trackers record what happens inside a run. nodus records how runs were executed and what they cost, and works alongside a tracker. |

**What nodus does not do (yet):**
- schedule across machines or users;
- enforce CPU or GPU limits (it counts slots and resources, it doesn't measure them);
- deliver notifications outside the store.

See the [roadmap](https://github.com/manuelblancovalentin/nodus#roadmap).
