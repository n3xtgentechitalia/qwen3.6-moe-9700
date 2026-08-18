# Contributing

## Ground rule: every number in the docs is measured

This repository documents a hardware-specific tuning result. A change to a
default in `.env.example` is only accepted with the measurement that motivates
it: the `scripts/bench.py` output, the concurrency levels used, and the raw
JSON added under `results/`.

Estimates are welcome in prose, but they must be labelled as estimates. Several
figures in `docs/tuning.md` exist precisely because an earlier estimate was
off by ~20%.

## Before opening a pull request

```bash
make lint     # shellcheck + yaml + compose validation
make test     # unit tests, no GPU required
```

Both run in CI on every push. `make test-integration` needs the model loaded
and a reachable endpoint, so it is not part of CI.

## Commit messages

Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`,
`perf:`). For `perf:` include before/after tok/s in the body.

## Documentation is bilingual

`README.md` (English) and `README.it.md` (Italian) must stay in sync. Files
under `docs/` are English only. If you only speak one of the two languages,
open the PR anyway and say so — a maintainer will mirror the other side.

## Contact

Alessio Giustini <info@n3xtgentech.it> — Next Gen Technologies Italia, https://www.n3xtgentech.it
