# Using the dashboard

> **Status:** active · **Owner:** `tico` · **Tracks:** GAL-F0056, GAL-F0057

## Who this is for

You, the owner. You want to glance at one page and know: is anything waiting on me, is any work stuck, and are the services
healthy. You also want to see where each feature stands. The page only shows; it never changes anything.

## Overview

The dashboard has two pages, switched from the menu at the top.

- **Summary** is the landing page. It shows **only problems**, in three areas: *Waiting on you*, *Execution* and *Health*.
  An area with no problem says "Nothing to report".
- **Initiatives** lists **every registered feature that is still active** and where it stands. It is a status list, not a list of problems. The page calls a feature an "effort" in some messages; they mean the same thing.

The page refreshes by itself every 10 seconds and flags data that is more than about 45 seconds old. If it cannot reach its sources, a
banner says so instead of showing a calm screen.

```mermaid
flowchart LR
    A[Open the page] --> B{Menu}
    B -->|Summary| C[Waiting on you / Execution / Health]
    B -->|Initiatives| D[Every registered feature with its stage]
    C --> E[Expand a row for the detail and how to fix it]
    D --> F[Sort, filter, expand a row for documents]
```

## Starting it and opening it

1. From the repo root, run `dev-env/dev-env start`. It starts the dashboard together with the services it watches, and it keeps
   running after you close the terminal. First-time setup is `dashboard/setup.sh`.
2. Open `http://localhost:8300` in a browser on the same computer.
   The Initiatives page is `http://localhost:8300/#initiatives`.
3. To stop only the dashboard: `systemctl --user stop graphmind-dashboard`. To stop everything: `dev-env/dev-env stop`. That
   also loses the code graph (`ccg-falkordb`, about 36 minutes to rebuild, several hours on a busy
   computer: 3 h 22 min measured once) and cuts the connections of open agent sessions; it
   asks first when work is unfinished or other sessions are open.

Opening it from your phone or another computer is not confirmed to work yet. The steps to check it are in
`dashboard/README.md`, section "Reaching it from the LAN".

## Walkthrough: reading the Summary

1. Look at the three area headings. A small count next to a heading is the number of problems in it. The count is coral when at
   least one is urgent and sand when all are routine.
2. Each problem row says **Urgent (▲)** or **Routine (○)** in words, and urgent rows come first. The row leads with a short title;
   the smaller line under it is the exact file, item or service.
3. Click a row to expand it. You get the facts, then three short answers:
   - **What it means**
   - **How to fix it**: where a command helps, it is shown as text you can select and paste into a terminal. The page never
     runs anything for you.
   - **Why it matters**
4. Each area shows at most 8 rows; the rest are under "N more", with "(K urgent)" added when any hidden row is urgent.

What the areas contain:

| Area | What appears |
|---|---|
| Waiting on you | A work unit paused with a question for you; a requirement marked ready for design that has no plan yet; a review whose verdict is "needs changes" on a document that is still open |
| Execution | Work that cannot proceed because something it needs is not met; a notice when the coordination graph is behind the files |
| Health | `falkordb-dev`, `ccg-falkordb`, the falkor-chat server and the `cypher` tool server, up or down with a short reason |

Two things to know:

- **Nothing to report is only as good as what is recorded.** Work whose dependencies were never written down cannot show as
  blocked. The line "Needs recorded on N of M units; Depends on recorded on N of M items", which you open with "Coverage" at the foot of the Execution area, tells you how much is covered.
- **A problem caused by another problem** (for example falkor-chat down because `falkordb-dev` is down) appears muted under its cause
  and is not counted twice.

If a source cannot be read, you see a notice ("Cannot read ...") that counts as a problem. It is never shown as all clear.

## Walkthrough: reading the Initiatives page

Each feature is one row with a title and one line: **Stage**, **Progress**, **Blocked by**, **Changed**. Expand it for its ID,
component and documents.

```mermaid
stateDiagram-v2
    [*] --> Requirements: a requirements document exists
    Requirements --> Design: a plan exists
    Design --> Building: a unit of its ledger has started
    Building --> Testing: a test plan exists
    Testing --> Delivered: delivery recorded, nothing left open
    Delivered --> Archived: all its documents archived or superseded
```

The stage is the furthest point the files prove it reached. Some features skip steps, so a feature can show a later stage than
you expect without having passed through every one.

- **"not recorded"** means the files do not say. It never means zero or "no". Many older features have only prose, so they have no
  stage. The coverage line above the list says for how many features each fact is recorded.
- **Markers.** An open feature that is blocked, waiting on you, or unchanged for **14 days or more** is marked Routine with its
  reason (Blocked, Waiting on you, Stale: N days) and listed first. Delivered and archived features are never marked, and neither is a feature whose "Changed" reads "not recorded" (it cannot be called stale without a date).
- **Delivered and archived** features sit in a collapsed section that you open yourself.
- **Changed** is the date of the newest commit touching the feature's documents, or the file time for a document you edited but have not
  committed yet.

### Sorting and filtering

| Control | What it does |
|---|---|
| Sort | Default (marked first, then newest change), stage, component or last change |
| Stage | By default "With a recorded stage". Pick one stage to see only that stage; "Everything" and "No recorded stage" show the rest |
| Component | One component at a time |
| Blocked or waiting on me | Only the marked ones |

When features are hidden, the page says how many ("N efforts with no recorded stage hidden", "M more hidden by your filter"). What
is shown plus what is hidden always equals the registered total. To reset: set Stage to "Everything", Component to "All components", Sort to Default, and untick "Blocked or waiting on me".

Your choices are remembered in **this browser** and survive a reload. Another browser or device keeps its own.

## FAQ / troubleshooting

**The page shows a banner above the data.** The rows stay on screen, but what you see may be out of date (on a first load that never worked, it says "No data"). The page could not reach the dashboard process, or its data is more than about 45 seconds old.
Expand the banner for what to do; usually the process is not running.

**`ccg-falkordb` is shown unhealthy.** Its store is not running (it has no persistence, so a restart means a rebuild). Expand the row
for the fix.

**"Coordination graph is behind the files".** The coordination graph (the database copy of the coordination files) is older than the files. The row lists the
files and the command to bring each up to date. Run it yourself from the repo root.

**All dates read "not recorded".** The dashboard cannot use `git`. Expand the "git unreadable" notice.

**The computer restarted.** Nothing starts by itself: run `dev-env/dev-env start`; an open tab shows the out-of-date banner meanwhile.

**I can open it on the computer but not from my phone.** See "Starting it and opening it": this is not confirmed yet.
