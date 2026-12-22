# Repository guidance for coding agents

This repository is the maintained companion code for *Machine Learning for Trading,
3rd Edition*. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the
[repository conventions](.github/copilot-instructions.md). Keep the scope of the
book, intentional conventions, and existing notebook and artifact contracts intact.

## Where to look

- [README.md](README.md): chapter map, environment setup, and execution entry points.
  Numbered chapter directories contain the paired notebook sources; `case_studies/`
  contains the case study pipelines, and `utils/` contains shared helpers.
- [tests/README.md](tests/README.md): test selection, fixtures, isolation, and
  prerequisites. Use a targeted command such as `uv run pytest tests/test_paths.py`
  for a relevant offline unit check when the environment is already available.
- [CONTRIBUTING.md](CONTRIBUTING.md): notebook pairing and provenance commands.
  Edit the `.py` source, never the generated `.ipynb` by hand.
- [.github/copilot-instructions.md](.github/copilot-instructions.md): canonical
  schema, result registry, Polars conventions, and prose/style requirements.

## Task execution and delivery

1. Confirm the repository, branch, and worktree status. Read the task's Issue and the
   applicable guidance before editing. If the requested scope, definition or acceptance
   criteria are unclear, clarify them rather than deciding implicitly.
2. Treat an Issue as the scope of one task; use the repository's existing tracker or
   Project for priority and task status when applicable. For cross-repository work,
   identify the primary Issue and link dependencies only when those links may be shared.
3. Protect existing local changes. Use a short-lived task branch and an isolated
   worktree when needed; submit to the intended repository's `main` via a pull request.
   Do not push directly to `main`, force-push, or use a destructive reset to discard work.
   Follow contribution conventions, and never submit credentials, private data,
   machine-specific paths, or unapproved generated artifacts.
4. Verify the affected behavior with the smallest applicable offline test first.
   Respect the test output isolation described in the tests guide. Do not download
   data, overwrite recorded results, start live trading, deploy, restart services, or
   delete data without explicit authorization. Do not run unrelated notebooks simply
   to demonstrate activity. Distinguish checks actually run from those not run.
5. Link the task Issue in the PR when available, keep one task per PR, and describe
   scope, commands and actual results, execution environment, unverified cases,
   compatibility/data effects, risks, rollback and any separate deployment needed.
   Disclose AI assistance as CONTRIBUTING.md requires. A merged PR is not a deployment.
6. Ordinary contribution commits and PR merges do not create release tags. If applicable,
   track planned versions in the existing release tracker and use only the repository's
   existing PR classification labels. Only an authorized maintainer should tag an exact
   verified default-branch commit, following existing versioning and upstream release
   practices; never overwrite a published tag. Release notes, rollback instructions and
   deployment status are separate from merge or tag status.
