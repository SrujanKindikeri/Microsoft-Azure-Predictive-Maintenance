# Module II — Git Workflow Guide

This document describes the practical Git commands used during Module II
(Logging, Exception Handling & Git Essentials).

> **Safety note:** No commands below are executed automatically. Nothing is
> pushed, force-pushed, or committed by the project code. The example branch
> used throughout is `module-2-logging`.

---

## 1. `git init` — initialise a repository

Create a new Git repository in the project root (run once):

```bash
git init
git branch -M main
```

`git init` creates a `.git`` directory that stores all version history.
`git branch -M main` renames the default branch to `main`.

---

## 2. `git clone` — copy a remote repository

```bash
git clone https://github.com/<user>/<repo>.git
cd <repo>
```

Cloning downloads the full history and sets up a remote called `origin`
pointing at the source URL.

---

## 3. `git status` — inspect the working tree

```bash
git status
git status --short
```

Shows staged, unstaged, and untracked files. Run this before any commit.

---

## 4. `git add` — stage changes

Stage specific files (preferred):

```bash
git add src/module_2/exceptions/custom_exceptions.py
git add tests/test_logging.py
```

Stage everything (use carefully):

```bash
git add .
```

---

## 5. `git commit` — record a snapshot

```bash
git commit -m "Module II: add logging configuration and custom exceptions"
```

For multi-line messages:

```bash
git commit -m "Module II: add logging configuration" -m "Detailed body line."
```

---

## 6. `git push` — upload local commits to the remote

First-time push of a new branch:

```bash
git push -u origin module-2-logging
```

Subsequent pushes:

```bash
git push
```

> Never use `--force` unless you fully understand the consequences — it
> rewrites remote history and can discard others' commits.

---

## 7. `git pull` — fetch and merge remote changes

```bash
git pull origin main
```

`pull` = `fetch` + `merge`. To see what would change without merging:

```bash
git fetch origin
git log HEAD..origin/main --oneline
```

---

## 8. `git branch` — list, create, or delete branches

List branches:

```bash
git branch            # local branches
git branch -a         # include remote branches
```

Create a new branch (without switching):

```bash
git branch module-2-logging
```

Delete a fully-merged branch (safe):

```bash
git branch -d module-2-logging
```

---

## 9. `git switch` — move between branches

Switch to an existing branch:

```bash
git switch module-2-logging
```

Create and switch in one step:

```bash
git switch -c module-2-logging
```

---

## 10. `git merge` — combine branches

```bash
git switch main
git merge module-2-logging
git push origin main
```

If the merge is clean, Git creates a merge commit automatically. If there
are conflicts, see the next section.

---

## 11. Resolving merge conflicts

When two branches modify the same lines, Git pauses and marks conflicts:

```text
<<<<<<< HEAD
This is the current branch version.
=======
This is the incoming branch version.
>>>>>>> module-2-logging
```

Resolution steps:

1. Open the conflicted file(s):
   ```bash
   git status   # lists files with conflicts
   ```

2. Edit each file, keeping the correct content and removing the markers
   (`<<<<<<<`, `=======`, `>>>>>>>`).

3. Stage the resolved files:
   ```bash
   git add <resolved-file>
   ```

4. Complete the merge:
   ```bash
   git commit
   ```

To abort a merge and return to the pre-merge state:

```bash
git merge --abort
```

---

## Example workflow for Module II

```bash
# From main, create a feature branch
git switch -c module-2-logging

# Make changes, then stage and commit
git add src/module_2/ tests/ scripts/run_module_2.py reports/MODULE_2_GIT_WORKFLOW.md
git commit -m "Module II: logging, exceptions, utils, tests, demo script"

# Push the branch to the remote
git push -u origin module-2-logging

# After review, merge into main
git switch main
git pull origin main
git merge module-2-logging
git push origin main

# Clean up the merged branch (optional)
git branch -d module-2-logging
git push origin --delete module-2-logging
```

---

## Current repository state verification

To verify the current Git state without modifying anything:

```bash
git status
git log --oneline -5
git branch -a
git remote -v
```

These commands are read-only and safe to run at any time.
