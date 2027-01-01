# Pipeline, architecture and maintenance guide

## Scope and architecture

Spark Qwen4. Original CPU-only planning reference for Qwen4 text architecture. `qwen4_reference.py` models separate main, PLE n-gram embedding and MTP parameter groups, historical KV and indexer/recurrent/convolution payload hypotheses. The sparse oracle takes synthetic block scores and enforces valid causal blocks, partial-tail truncation, fixed tie handling and stable attention over selected tokens. `tests/test_reference.py` validates numeric/cycle-free inputs and CLI results. No vision encoder, learned QSA indexer or MTP runtime is implemented.

Independent research, not a delivered inference engine. Read [README.md](README.md) and [AGENTS.md](AGENTS.md). Configuration reviewed 2027-01-01 at [b9edd6fe1288](https://github.com/tbols2721/spark-qwen4/tree/b9edd6fe128833d04643b426c342fd3c78c80d35). Preserve source/terms and explicit distinction between arithmetic, synthetic correctness and measured hardware evidence.

## Current CI

[Offline reference checks](.github/workflows/check.yml) runs on pull requests, pushes to main and manual workflow dispatch. One job `reference` (Ubuntu 24.04, 10 min). Pinned checkout with credentials not persisted → `python3 .github/ci/check_source.py` → redacted Gitleaks snapshot → `python3 -m unittest discover -s tests -v`.

Default permissions are `contents: read`; Actions are pinned to complete SHAs. No publisher, GPU runner, deploy or model download job exists. Manual dispatch only repeats offline checks. No custom secret is referenced; the built-in checkout token is short-lived and not persisted. Do not configure PATs, model API keys or credentials for this pipeline.

## Local verification

Python 3.11+ standard library, Git and Bash; local CPU reference requires no package manager or network. Use an isolated source checkout. The Gitleaks step separately needs Bash, curl, tar, SHA-256 tooling and access to its public tool release. Run the existing CPU-only commands on synthetic data:

```sh
python3 .github/ci/check_source.py
python3 -m unittest discover -s tests -v
python3 qwen4_reference.py plan --tokens 262144
python3 qwen4_reference.py plan --tokens 1048576 --kv-bytes 1 --ple-resident-percent 25
python3 qwen4_reference.py oracle
git diff --check
```

CPU oracle and CLI cases exercise synthetic future-block refusal, stable causal selection/ties, byte calculations, bounded input and explicit hypothetical residency. They do not compare actual logits, learned indexer, checkpoint contents or GPU performance. Do not start vLLM, load a tokenizer or fetch the model for CI.

## Security checks and trust boundaries

Inventory checks all tracked paths for real regular UTF-8 files, constrained suffixes (`.md`, `.py`, `.yml`, `.sh` and `.gitignore`), ≤128 KiB, non-symlink/no NUL, Python AST and shell syntax. Known credential signatures report only labels/paths with values withheld; not a comprehensive scanner.

`bash .github/ci/secret-scan.sh` downloads Gitleaks 8.30.1 over HTTPS, verifies its pinned archive SHA-256, uses default rules with no repository allow/inline suppressions and scans a clean committed snapshot with 100% redaction. It does not scan ignored data, local environments or complete Git history. Stop on acquisition, integrity or scanner error. Do not expose matched values, copy private files, or relax the exact source boundary. There is no third-party Python dependency graph in this milestone, and no dedicated CodeQL, package-advisory or OS vulnerability scan is configured.

No credentials, host identifiers, real prompts, user configurations, logs, model weights, checkpoints or compiled runtime binaries belong in Git, tests or CI artifacts. Do not inspect real model files, caches or local GPU state when documenting or testing this project. Rotate or revoke a confirmed leaked token and review historical exposure separately. Upstream artifacts and licenses are external; a source URL/model card or public project does not grant redistribution rights. Preserve origin citations and current independent-source license posture.

## Numerical limits and staged future work

Historical KV remains retained in the model ledger: a restricted QSA access window is not proof that storage can be evicted. Optional PLE residency changes logical bytes only; no offload staging, disk performance or positive fit claim. Main/PLE/MTP counts are rounded model-card figures; the pinned text config and floating card must remain distinct. Preserve Apache-2.0 upstream reference and avoid claiming that it licenses independent project or authorizes redistribution.

Before any separately approved actual model experiment, review exact model/tokenizer/config/runtime revisions and license, model-supplied code risk, bounded metadata-first loading, actual numerical tolerance and small CPU oracle agreement. Plan explicit resource limits and abort conditions. Match actual tokens, precision and context to a separately reviewed baseline; report failures, measured memory, sample count and uncertainty rather than predicted or selected best-case results. Do not execute that work via this routine documentation/test pipeline.

## Change control, release and rollback

Active main rules require pull requests with resolved review threads, up-to-date successful status contexts `reference`, and no bypass actors; required approval count is zero, independent review remains project practice. Default-branch deletion/non-fast-forward and version-tag updates/deletion are blocked. Use normal reviewed PRs, not administrative bypass or forced changes.

Main merge publishes source only. No build artifact, model package, registry, benchmark or endpoint is released or deployed. Verify exact head and main checks. Do not update tags, overwrite an asset or mint a release for a documentation-only change. Future GPU or model runtime deployment is separate work requiring explicit approval; no built runtime can be rolled back by this pipeline.

If a bounded source gate, test or scanner fails, inspect exact job and redacted output, fix the underlying source or numerical issue, and rerun. Preserve original source and exact reviewed provenance. Revert changes through a reviewed PR rather than retagging or rewriting history. Keep synthetic plan results separate from operating device evidence and preserve user local data.
