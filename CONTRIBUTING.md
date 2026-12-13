# Contributing

Start with a reproducible problem or a clear user outcome. Check existing issues and pull requests before opening new work. Keep each change small enough to review and preserve work already in progress.

## Set up

Follow the [Windows](docs/setup/README_WINDOWS.md) or [macOS](docs/setup/README_MAC.md) guide for an isolated developer demo or operator runtime. Hosted-service work also follows [deployment](docs/deployment.md), [account persistence](docs/service-persistence.md) and [configuration](docs/configuration.md). Use isolated source, account and test data directories; preserve real users and the serving library. Keep private documents, databases and model files outside the public change. Learners access the hosted website by link; they do not install the backend or maintain a local library. Source-checkout execution is an operator and developer workflow.

Before starting from a clean checkout:

```bash
git fetch origin
git switch main
git pull --ff-only origin main
git switch -c fix/descriptive-name
```

Save local work before switching or updating branches. Use names such as `fix/attachment-source-scope` or `docs/local-setup`; use `codex/` for branches created by Codex. Names and titles should describe the change. Personal role codes, classroom milestones and internal acceptance assignments do not belong in public titles or documentation.

## Required documentation updates

Any change affecting installation, configuration, application use, APIs/user flows, storage/architecture, deployment/recovery or the contribution/testing process must inspect and update **README.md and CONTRIBUTING.md**, together with the relevant `docs/` guides, platform instructions and examples, in the same change. If either entry file is unaffected, give a specific reason in the pull request; do not add cosmetic edits. Missing required documentation leaves the change incomplete.

Keep hosted and local instructions consistent with actual code and validated commands. Distinguish implemented behavior, required acceptance and verified deployment. Keep operator and developer setup accurate; end-user delivery requires the hosted website, without a local installation. Changes to structure must also update the documentation index and affected paths/links. Public guides are the product and operations manual; private checkpoints are not public documentation.

## Make and verify a change

1. Read the relevant implementation, tests and recent changelog entries.
2. Reproduce the defect or define the intended behavior. Before editing application behavior, identify shared dependencies, define the expected result, and plan both the direct regression and the whole-application cases. For a defect, verify that the direct regression fails on the baseline for the reported reason when feasible. Add new permanent tests to the matching existing domain module under `tests/` rather than spawning a new file per change; run one-off verification scripts only in an ephemeral system temp directory and delete them right after use.
3. Update the implementation and affected documentation. Do not alter expected results to conceal a failure.
4. Run the checks in [Testing](docs/testing.md), including `python scripts/ops/check_history.py --base origin/main`, and verify the direct regression. For any application behavior change, run the [whole-application regression cases](docs/testing.md#whole-application-regression-cases) sequentially, including flows outside the fix. Report the environment, commands, results for all three flows, and reasons for any unrun checks. Clean `.pytest_cache/`, `__pycache__/`, and disposable test artifacts after finishing.
5. Add a concise entry under **Unreleased** in [CHANGELOG.md](CHANGELOG.md). Describe the user-visible result and any compatibility or data migration impact.
6. Review the complete diff, including new files, for private content, internal business/training/experiment/evaluation/answer-comparison data, and unrelated edits.

Documentation-only changes need a link, command and factual review; tests that do not apply may be marked N/A with a reason. Model behavior changes also need real-model evaluation and a separate content review.

## Pull requests

Use a concrete title, for example `fix: keep attachment scope in follow-up questions`. Explain the problem, resulting behavior, validation and remaining limits. Link the issue when relevant; do not close unrelated or assigned work automatically.

Use the [pull request template](.github/pull_request_template.md). A reviewer should be able to understand and reproduce the result without reading a chat or an internal work log. Keep private evidence and operational handoffs out of the PR.

The repository owner merges after review and required checks. Approval and merge permission are separate controls. Do not bypass protection to work around failing tests. See [repository maintenance](docs/repository-maintenance.md). Automated reviewers use [AGENT.md](docs/governance/AGENT.md); the [project agent rule](.agents/rules/study-agent.md) keeps workspace constraints consistent.

## Source and data safety

- Commit technical application code, synthetic fixtures, reusable tests, and technical public documentation only.
- Keep `.env`, credentials, personal uploads, conversation history, SQLite databases, embeddings, datasets, model weights, and all internal business, model-training, experimentation, evaluation scorecard, and answer-comparison files or metrics out of Git. Never force-add ignored assets or hardcode local audit/run directories in tracked source files.
- Preserve per-account isolation, early ASGI body/rate-limit/security-header admission guards (`backend/request_admission.py`), bounded FIFO GPU queue fairness (`backend/dialogue.py`), upload storage quotas, and infrastructure readiness checks (`/api/health`, `/api/status`, `scripts/ops/backend_service.py`) when modifying backend routes or environment configuration.
- Preserve original source files. Keep uncertain extraction or OCR explicitly unresolved.
- Use one writer for each canonical index or model operation, and coordinate inference through the existing resource locks.
- Do not change the serving model, activate an adapter (`qa-9b.json`, `practice-9b.json`, `planner-9b.json`), or start training as a side effect of a software fix; keep unaccepted candidates in `HOLD` and verify offline readiness gates read-only with `python scripts/evaluation/audit_adapter_readiness.py --root . --strict`.

Report suspected credential exposure privately to the repository owner and revoke the affected credential promptly. See [Security](SECURITY.md).

## Publish verified changes

After an important change or defect fix, complete the applicable checks, review the diff for private data, commit to the feature branch, push it to origin, and open or update its pull request. This is standing project authorization; contributors and agents should not wait for another reminder. Keep a failing or incomplete change local with its concrete blocker. Do not publish weights, private sources or operational reports. This rule does not authorize merging main, bypassing branch protection, training or adapter activation.
