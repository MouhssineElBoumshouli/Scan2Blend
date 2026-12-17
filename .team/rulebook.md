# Project rulebook

Keep this file under 1,500 words. Every agent on the team reads all of it before its first change, so cut anything that is not a rule.

## What this project is

One or two sentences.

## How we work

- Branches, commits and pull requests.
- Who reviews what.

## Code rules

- The rules a new teammate would get wrong.

## Do not touch

- Files or folders that need a human first.

## Shared files

- Files everyone adds to, like a routes list; no overlap warnings for these.

## Decisions

Write one short file per decision in `.team/decisions/NNNN-short-title.md`, starting with:

```
---
title: Short title
author: Your name
date: YYYY-MM-DD
files: [src/a.ts, src/b/]
commit: output of git rev-parse HEAD
---
```

Then say what was decided and why, in a few lines. Code always wins over these notes.
