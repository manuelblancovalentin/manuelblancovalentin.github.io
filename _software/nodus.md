---
title: "🧶 Nodus: Job manager & live process monitor"
collection: software
category: software
permalink: /software/nodus
excerpt: "Project-oriented job management and live process monitoring for shared Linux servers"
subtitle: "All your jobs. One place."
date: 2023-01-01
technologies: [Python, Machine Learning, Data Analysis]
card_badges: [Python, Linux, Workflow Automation]
github_url: 'https://github.com/manuelblancovalentin/nodus'
card_image: '/assets/nodus/media/logo-440.webp'
card_image_alt: 'Nodus logo'
description: 'A lightweight job manager and live process monitor for shared Linux servers, with a CLI, Python API, and interactive terminal dashboard.'
status: 'In-progress'
funding: 'Personal'
taxonomy:
  discipline: [computer-science]
  topic: [workflow-automation]
  technology: [python]
  organization: [personal]
  contribution: [lead-development]
  status: [ongoing]
---

## Nodus

[Explore the official Nodus website](/nodus/)

| Field | Value |
| --- | --- |
| Project | Nodus |
| Year | 2023 |
| Technology | Python |
| Type | Software |
| Role | Lead Developer |
| Funding | None |

### Project Overview

Originally created in 2023 and substantially rewritten in 2026, Nodus organizes jobs by project, tracks their processes and resource usage, and preserves execution history and logs. A CLI, Python API, and interactive terminal dashboard support computational work on shared Linux servers without root access or a central daemon.

The rewrite includes job dependencies and conditions, matrix flows, slots and priorities, scheduling, individual-job reruns, and passive observation of existing processes. {% if site.data.nodus.release.published %}The current public alpha is {{ site.data.nodus.release.version }}; use the pinned installation commands on the product page.{% else %}It is under active development as a 0.2 alpha; the legacy PyPI release is incompatible with it.{% endif %}

See the [product page](/nodus/) for a recorded dashboard demonstration, verified installation commands, and documentation links.

---

*GitHub repository: [Nodus](https://github.com/manuelblancovalentin/nodus)*
