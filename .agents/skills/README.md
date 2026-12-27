# Agent skills for pidx-photos

This directory contains agent skills used when working on the `pidx-photos` (internal `focal`) codebase. Pi discovers directories containing `SKILL.md` recursively.

## Project-specific skills

These skills encode the conventions and invariants defined in `AGENTS.md`, `PLAN.md`, and the `docs/` folder:

- `pidx-conventions` — architecture, naming, privacy, code-quality and branding rules.
- `pidx-tests` — testing with synthetic data, AAA phases, and the mandatory project checks.
- `pidx-face-recognition` — face detection, grouping, People UI and preset-download invariants.
- `pidx-semantic-search` — OpenCLIP semantic search, autotags, Explore and FAISS/index rules.
- `pidx-library-backup` — albums, trash, ratings, duplicates, watches, jobs, backup and restore.
- `pidx-packaging` — wheel/AppDir/AppImage/release invariants and base/AI-bundle separation.

## Public skills

The following skills are from [addyosmani/agent-skills](https://github.com/addyosmani/agent-skills), used under the MIT License. See `ADDYOSMANI-LICENSE` for the full text.

- `using-agent-skills` — meta-skill for discovering and invoking the right skill.
- `spec-driven-development` — define specs before implementing.
- `planning-and-task-breakdown` — break specs into tasks.
- `incremental-implementation` — implement changes in small, verifiable steps.
- `source-driven-development` — keep implementation aligned with authoritative docs.
- `test-driven-development` — red-green-refactor workflow.
- `code-review-and-quality` — five-axis review before merging.
- `debugging-and-error-recovery` — systematic debugging.
- `performance-optimization` — profile before optimizing and avoid premature optimization.
- `security-and-hardening` — security review and hardening checks.
- `documentation-and-adrs` — docs and architecture decision records.
- `git-workflow-and-versioning` — commit/branch/version conventions.
- `ci-cd-and-automation` — CI/CD pipeline work.

When project-specific rules conflict with a public skill, the project-specific skill (e.g. `pidx-conventions` or `pidx-tests`) takes precedence for this repository.
