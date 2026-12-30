# CLAUDE.md - Bloqade Lanes

## Project Overview

Bloqade Lanes is a component of QuEra's Neutral Atom SDK. It compiles quantum circuits down to physical atom movement instructions for neutral atom quantum processors (targeting the QuEra Gemini architecture). The compilation pipeline is: Circuit → Place (logical placement) → Move (physical moves) → Squin/Stim IR.

This is a hybrid Rust + Python package. The Rust crates provide a bytecode format, architecture specification, CLI tool, and C FFI library. The Python layer provides the quantum circuit compilation pipeline built on the Kirin IR framework.

## Build & Dependencies

- **Package manager**: `uv` (Python) + `cargo` (Rust)
- **Build backend**: Maturin (PyO3 bindings for Rust → Python)
- **Python**: >= 3.11 (tested on 3.11, 3.12, 3.13, 3.14)
- **Rust**: stable toolchain
- **Source layout**: `python/bloqade/lanes/` (Python), `crates/` (Rust)
- **Key Python deps**: kirin-toolchain (IR framework), bloqade-circuit, bloqade-geometry, rustworkx, numpy, scipy
- **Key Rust deps**: pyo3, serde, clap, cbindgen, thiserror

### Setup

```bash
uv sync --dev --all-extras --index-strategy=unsafe-best-match
# or: just sync
```

For full development (including CLI + C library):
```bash
just develop
```

For Python extension only:
```bash
just develop-python
```

### Supporting the 3.11 floor

`requires-python` is `>= 3.11` (kirin-toolchain 0.23 dropped 3.10), but
`.python-version` pins 3.12, so most local work never touches the floor. Two
settings keep it honest:

- **Ruff** targets `py311`, so its autofixes cannot "modernize" code into
  3.12+-only constructs.
- **Pyright** is pinned to `pythonVersion = "3.11"`. Without it, a 3.12-only
  symbol reintroduced behind `if TYPE_CHECKING` (`typing.override`) would pass
  lint *and* the 3.11 test job, since it is never imported at runtime.

The lockfile still forks at 3.12: the 3.11 job resolves a few packages one
release older (currently scipy and `deprecated`, plus the transitive networkx
and contourpy). Unlike the old 3.10 fork, this doesn't follow the floors in
`dependencies`. Only `deprecated` (on 3.11) and the capped `kahip`
(everywhere) resolve to theirs, so the numpy, scipy, rustworkx and
typing-extensions floors go untested.

## Common Commands

All tasks use `just` (rust-just):

```bash
# Python
just coverage          # Run Python tests with coverage + generate XML report
just coverage-run      # Run Python tests only
just coverage-html     # Generate HTML coverage report
just doc               # Build and open documentation site in browser
just doc-all           # Build documentation site (book + Rust API)
just doc-book          # Build mdBook only
just doc-rust          # Build Rust API docs only
just doc-deploy <ver>  # Deploy versioned docs (e.g. dev, v0.5.0)
just install-mdbook    # Install pinned mdBook version
just test-python       # Run Python tests via pytest
just benchmark-physical # Run + compare the physical routing benchmark suite
just benchmark-logical  # Run + compare the logical routing benchmark suite

# Rust
just test-rust         # Run Rust tests (core + cli crates)
just check             # Type-check Rust (no linking)
just format            # Format Rust code
just format-check      # Check Rust formatting
just lint              # Run clippy on core + cli crates
just check-header      # Verify C header freshness
just test-c-ffi        # Build and run C FFI smoke test
just cli-smoke-test    # CLI bytecode validation tests

# Combined
just test              # Run all tests (Rust + Python)

# Packaging
just build-cli         # Build CLI in release mode
just stage-clib        # Stage CLI + C lib for wheel packaging
just build-wheel       # Build Python wheel with bundled CLI + C lib
just develop           # Dev install with bundled CLI + C lib
just set-version <ver> # Set the version in pyproject.toml, Cargo.toml, uv.lock (see Releases)
```

Direct test run: `uv run coverage run -m pytest python/tests`

## Benchmarks

The routing benchmark harness (`python/benchmarks/`) compiles a fixed set of
kernels across every search strategy and records per-case metrics. CI runs
`just benchmark-physical` and `just benchmark-logical`, each of which compares
the fresh run against a committed baseline CSV and **exits non-zero on any
difference** — so a change that shifts routing behaviour will fail CI until its
baselines are regenerated and committed.

Committed baselines:

- `python/benchmarks/harness/latest_physical.csv`
- `python/benchmarks/harness/latest_logical.csv`

### Kernels

Each kernel module under `python/benchmarks/kernels/<bucket>/` holds one
`@squin.kernel` that ends in `squin.broadcast.measure` over every qubit. A
case the logical suite runs needs a second kernel in the same module, under the
temporary `@logical_kernel` decorator (`kernels/_logical.py`), that ends in
`steane713.terminal_measure` instead. The logical pipeline accepts only that
measurement, and a registry test fails if a logical-suite case lacks one.
Without a terminal measurement, `EliminateLocalRz` writes the leftover Z frame
back as `LocalRz`, which lowers the estimated fidelity.

### When to regenerate

Regenerate whenever a change alters the deterministic benchmark metrics
(`success`, `move_count_events`, `move_count_lanes`, `estimated_fidelity`,
`nodes_explored`, `max_depth_reached`). Common triggers:

- Changes to the bundled Gemini ArchSpecs (`python/bloqade/lanes/arch/gemini/`),
  including lane transport paths — `MoveMetricCalculator` derives lane durations
  from path segment lengths, which the entropy strategies use to weight bus
  selection.
- Changes to move metrics, search strategies, the Rust solver, or the benchmark
  kernels/registry.
- Changes to the defaults resolved by `make_physical_placement_strategy` —
  placement family, `backwards_search`, `block_spectators`, `search_budget`,
  `move_solutions_per_layer`, NoHome's `mover_selection`. The `pipeline_default` strategy row deliberately
  leaves these unpinned so it tracks whatever `PhysicalPipeline` gives a user
  who passes no strategy; that is the row's entire purpose, so a default change
  is *expected* to move it.
- Changes to the placement strategy `LogicalPipeline` builds when given none.
  The logical suite's `logical_pipeline_default` row tracks it the same way.
  (The logical suite's `pipeline_default` row is the *physical* factory run on
  the logical spec, so it does not track `LogicalPipeline`.)

`wall_time_ms` varies run-to-run and is **not** part of the comparison; do not
treat wall-time noise as a real diff. It also varies by machine, so do not
compare a fresh local run's wall times against the committed baselines.

### How to regenerate

1. Ensure a complete environment — the benchmark kernels need the optional
   extras (e.g. `cirq`), or cases fail with import errors that look like solver
   regressions:

   ```bash
   uv sync --dev --all-extras --index-strategy=unsafe-best-match
   ```

2. Run each suite. The recipes write the default CSVs in place while comparing
   against them, so the working copy is updated even when they report an exit-1
   difference:

   ```bash
   just benchmark-physical
   just benchmark-logical
   ```

   To regenerate without the compare gate (e.g. to a scratch file), call the CLI
   directly: `uv run python -m benchmarks.cli --architecture physical --output <path>`.

3. Inspect the diff. Confirm the `success` column is unchanged (no new failures)
   and that metric shifts are explained by your change. The physical suite
   includes large cases that are expected to fail for some strategies — those
   pre-existing failures should stay put.

4. Confirm determinism before committing: re-run once and diff the deterministic
   columns — they must be identical run-to-run. Then commit both CSVs alongside
   the change that caused them.

## Search behaviour net

`crates/bloqade-lanes-search/tests/behaviour/` is a Rust suite that detects any
behaviour change in `bloqade-lanes-search`. It runs with `just test-rust`, in
about 3 s. It records every case's outcome in
`crates/bloqade-lanes-search/tests/fixtures/behaviour/golden.txt`: status, layer
and lane counts, cost, expansions, proof verdict, final placement, a plan digest,
bound statistics, and the placement attempt log. Any difference fails the test,
with a diff.

- **Layout.** `cases.rs` is the case corpus, as plain data. `interface.rs` is the
  *only* module that imports the crate, and a guard test enforces that. If an API
  change breaks the build, fix `interface.rs`, not the cases.
- **When the golden fails.** An unintended diff is a regression. An intended one
  (a deliberate behaviour change) needs the golden regenerated in the same commit:

  ```bash
  BEHAVIOUR_BLESS=1 cargo test -p bloqade-lanes-search --test behaviour
  ```

  Review the diff: only the cases your change should affect may move.
- **Adding cases.** When a change reaches a path the corpus does not cover, add a
  case. Keep instances small; the suite runs in a debug build. Put inline
  expectations (`Expect`) only on answers derivable by hand, and only for the
  strategies that must find them.
- **Architecture fixtures.** Besides the bundled Gemini specs, cases run on
  snapshots of the crate's synthetic unit-test specs in
  `tests/fixtures/behaviour/arch/`. They are copies, not live links, so a change
  to `src/test_utils.rs` does not move this golden.
- **Debug only.** The golden is recorded in a debug build, so under `--release`
  the golden comparison is skipped.
- **Micro-benchmarks.** `just bench-search [filter]` (`benches/behaviour.rs`, divan)
  times the corpus's search-heavy cases in a release build: the hard instances,
  the four-pair CZ stages and the anticipatory cases, about 7 s in all. It reports
  expansions per second where a case expands nodes, and times engine construction
  per architecture separately. It includes the net's own files, so every timed
  case is also pinned by the golden. Use it to compare before and after on one
  machine; it is not a CI gate, because wall time varies.

## Move Policy DSL

The Move Policy DSL lets you author search policies in Starlark (a deterministic Python-syntax subset) instead of Rust. Policies are invoked through a sidecar `PolicyRunner` (sibling to `MoveSolver`) so the strategy-based solver surface stays untouched:

```python
from bloqade.lanes.bytecode import PolicyRunner
import json

runner = PolicyRunner(arch_json)
result = runner.solve(
    initial={0: loc_a, 1: loc_b},
    target={0: loc_c, 1: loc_d},
    blocked=[],
    policy_path="policies/autotune/candidate.star",
    policy_params={},              # optional PARAMS_OVERRIDE values
    max_expansions=10_000,
    timeout_s=30.0,
)
print(result.policy_status)        # "solved" / "fallback: ..." / etc.
print(json.loads(result.policy_params))  # echoes the override dict
```

The strategy-style entry point is `PolicyPlacementStrategy(traversal=PolicyTraversal(policy_path=...))` in `bloqade.lanes.heuristics.physical.policy_movement` — wire that into `PhysicalPipeline` or the autotune harness in place of `PhysicalPlacementStrategy`.

A policy is a single `.star` file exporting `init(root, ctx) -> GlobalState` and `step(graph, gs, ctx, lib) -> Action | list[Action]`.

### Sandbox constraints

Policies are evaluated in a deterministic sandbox:

- No I/O, no network, no `load()` of external `.star` files.
- No randomness — all tie-breaking is via `lib.stable_sort` / `lib.argmax`.
- Per-tick step budget and per-solve heap cap (defaults configurable via `SandboxConfig`).
- `load("...", ...)` is rejected outright — each policy is a single self-contained file.

### Available primitives

Bound as Starlark globals into every policy environment:

- **Verbs** (returned by `step()` to drive the kernel): `insert_child`, `update_node_state`, `update_global_state`, `emit_solution`, `halt`, `invoke_builtin`.
- **Utilities**: `stable_sort(items, key_fn, desc=False)`, `argmax(items, key_fn)`, `normalize(values)`.
- **Per-solve handles**: `graph` (read-only `SearchGraph` view), `lib` (distance/mobility/candidate-pipeline helpers), `ctx` (architecture, targets, blocked).

Use `policies/primer.md` as the API reference before authoring new policies.

### Implementation status

This is Plan A: the `bloqade-lanes-dsl-core` crate (shared substrate) plus the Move Policy DSL inside `bloqade-lanes-search`. Plan B (a parallel Target Generator DSL) and Plan C (DFS/BFS/IDS reference policies, CLI harness, auto-generated primer) are documented as follow-ups in `docs/superpowers/plans/2026-04-29-move-policy-dsl.md`.

## Linting & Formatting

Pre-commit hooks enforce all checks. When hooks must be bypassed (e.g. committing on orphan branches like `gh-pages` that lack `.pre-commit-config.yaml`), use `git commit -n`.

The CI lint pipeline runs:

### Python
- **isort** (profile=black, src_paths=python/bloqade)
- **black** (line-length=88)
- **ruff** (target=py311)
- **pyright** (on python/)

### Rust
- **cargo fmt** (all crates)
- **cargo clippy** (core + cli crates, -D warnings)

Run manually:
```bash
# Python
uv run black python
uv run isort python
uv run ruff check python
uv run pyright python

# Rust
cargo fmt --all
cargo clippy -p bloqade-lanes-bytecode-core -p bloqade-lanes-bytecode-cli --all-targets -- -D warnings
```

## Code Conventions

- Absolute imports from `bloqade.lanes` namespace
- snake_case for files/functions, PascalCase for classes
- Extensive type annotations (enforced by pyright)
- Heavy use of Python dataclasses
- Built on Kirin IR framework: dialects, analysis passes, rewrite passes
- Rust code follows standard Rust conventions (enforced by clippy + rustfmt)

## Project Structure

```
bloqade-lanes/
├── Cargo.toml              # Rust workspace root
├── Cargo.lock
├── pyproject.toml           # Maturin build config + Python project metadata
├── justfile                 # Task automation (pinned tool versions + all recipes)
├── book.toml                # mdBook configuration
├── crates/                  # Rust workspace
│   ├── bloqade-lanes-bytecode-core/     # Pure Rust: bytecode format, arch spec, validation
│   ├── bloqade-lanes-bytecode-python/   # PyO3 bindings (cdylib → _native module)
│   └── bloqade-lanes-bytecode-cli/      # CLI tool + C FFI library
├── python/bloqade/lanes/
│   ├── __init__.py          # Main package exports
│   ├── device.py            # Device interface
│   ├── logical_mvp.py       # Entry point for logical compilation
│   ├── types.py             # Custom IR types
│   ├── arch/                # Architecture definitions (Gemini)
│   ├── analysis/            # Analysis passes (atom state, placement, layout)
│   ├── dialects/            # Kirin IR dialects (move, place)
│   ├── heuristics/          # Layout/scheduling heuristics
│   ├── layout/              # Layout representation (ArchSpec, Word, encoding, PathFinder)
│   ├── rewrite/             # Compilation passes (circuit→place→move→squin)
│   ├── validation/          # Validation passes
│   ├── visualize/           # Visualization and debugging tools
│   └── bytecode/            # Rust-backed bytecode module (PyO3 bindings)
│       ├── __init__.py      # Re-exports from _native
│       ├── _native.pyi      # Type stubs for Rust extension
│       ├── arch.py          # Python arch spec utilities
│       ├── exceptions.py    # Exception types
│       └── _clib_path.py    # C library path helpers
├── python/tests/            # Python tests
│   ├── bytecode/            # Bytecode-specific tests
│   └── ...                  # Tests mirror python/bloqade/lanes structure
├── tests/                   # Rust integration tests
├── docs/
│   ├── src/                 # mdBook source (SUMMARY.md, arch/, bytecode/)
│   ├── theme/               # Custom mdBook theme assets (version-switcher.js)
│   ├── scripts/             # Documentation deploy scripts (deploy_docs.py)
│   └── superpowers/         # Design artifacts
│       ├── specs/           # Spec / design documents (e.g. *-design.md)
│       └── plans/           # Implementation plans
├── examples/                # Architecture specs and sample bytecode programs
├── scripts/                 # Build/test utility scripts (non-docs)
├── demo/                    # Python demo scripts
└── dist-data/               # Staged artifacts for wheel packaging (gitignored)
```

## Commit Message Convention

This project follows [Conventional Commits v1.0.0](https://www.conventionalcommits.org/en/v1.0.0/).

### Format

```
<type>[optional scope]: <description>

[optional body]

[optional footer(s)]
```

### Types

| Type | Purpose |
|------|---------|
| `feat` | New functionality (SemVer MINOR) |
| `fix` | Bug fix (SemVer PATCH) |
| `docs` | Documentation only |
| `style` | Formatting, whitespace (no logic change) |
| `refactor` | Code change that neither fixes a bug nor adds a feature |
| `perf` | Performance improvement |
| `test` | Adding or correcting tests |
| `build` | Build system or external dependencies |
| `ci` | CI configuration and scripts |
| `chore` | Other changes that don't modify src or test files |

### Scopes

Use the crate or subsystem name as scope when the change is focused:

- `core`, `python`, `cli` — crate-level scopes
- `arch`, `bytecode`, `ffi` — subsystem scopes
- Omit scope for cross-cutting changes

Examples:
```
feat(bytecode): add new SWAP instruction encoding
fix(python): correct exception mapping for LaneGroupError
docs: update AGENT.md with commit conventions
refactor(arch): simplify Grid validation logic
ci: add pyright to lint workflow
```

### Breaking Changes

Signal breaking changes in one of two ways:

1. **Footer**: Add `BREAKING CHANGE: <description>` in the commit footer
2. **Type suffix**: Append `!` before the colon — e.g., `feat(bytecode)!: redesign instruction encoding`

Breaking changes map to SemVer MAJOR.

### Rules

- The description MUST immediately follow the type/scope prefix colon and space
- The body, if present, MUST begin one blank line after the description
- Footers, if present, MUST begin one blank line after the body
- Use imperative mood in the description ("add", not "added" or "adds")

### Pull Request Titles

- Every PR title MUST follow the Conventional Commits format above (`<type>[optional scope]: <description>`) — the same `type`, `scope`, `!`, and imperative-mood rules apply.
- The title is the source of truth for automation: the PR labeler derives `category:` labels from its `type` prefix, and those labels drive the generated release-notes sections. A non-conforming title gets no label and falls into "Other Changes."
- Examples: `feat(bytecode): add SWAP instruction encoding`, `fix(python): correct exception mapping`, `perf(search): speed up entropy driver`.

### Releases

The version lives in three files that must move together: `pyproject.toml` (the source of truth, what PyPI publishes), `Cargo.toml` `[workspace.package]`, and the root entry of `uv.lock` (CI's `uv sync --locked` rejects a stale one). Change them through `scripts/next_version.py` (both paths below do) rather than by hand: the 0.13 cut edited them separately and missed `Cargo.toml` at first.

Patch releases are automated:

- Add the `release-patch` label to a PR into a `release-X-Y` branch before merging it. On merge, `.github/workflows/release-tag.yml` bumps the patch version in all three files, pushes the commit and a `vX.Y.Z` tag, and the tag starts `release.yml`.
- Label the release-branch PR itself. `backport.yml` deliberately does not copy `release-patch` from a `main` PR onto its backports, so whether a backport ships is decided by whoever merges it, after seeing it apply. Backport PRs only mention the label on branches that carry `release-tag.yml`.
- Merging without the label releases nothing; unlabelled backports ship with the next labelled one. To release what is already merged, dispatch `release-tag.yml` on the release branch (it has a `dry_run` input).
- A labelled PR from a fork cannot release, because GitHub gives fork runs no secrets. Its run stops with an error, and `release-fork-report.yml` opens an issue with the dispatch steps.

Minor releases stay manual. To cut 0.14, for example:

1. Branch `release-0-14` from `main`. It inherits `release-tag.yml` and the script, so patch releases work there from the start.
2. On it, run `just set-version 0.14.0`, then commit (`chore: release 0.14.0`) and push.
3. Push the `v0.14.0` tag by hand; that starts `release.yml`. Until it exists, the workflow refuses to release from the line (as it does a branch still reading `-dev`) rather than cut `0.14.1` and skip `0.14.0`, so a labelled merge before this step fails with an issue.
4. On `main`, run `just set-version 0.15.0-dev` in a PR (`chore: start 0.15.0-dev development`).
5. Create the `backport v0.14` label, which is what `backport.yml` matches, and point the backport line below at it and at `release-0-14`.

### Pull Request Labels

- Tag PRs with the `category: breaking change` label when they contain breaking changes. A Conventional Commit title (`feat!:` / `fix!:` or a `BREAKING CHANGE` footer) applies this label automatically via the PR labeler workflow.
- The PR labeler mirrors a Conventional Commit title prefix into the matching `category:` label (`feat:` → `category: feature`, `fix:` → `category: bug`, `perf:` → `performance: optimization`, `docs:` → `category: documentation`, `deps` scope → `category: dependencies`, `ci:`/`build:`/`chore:` → `devops: core`). These labels drive the release-notes sections defined in `.github/release.yml`; add them by hand when a title doesn't follow the convention.
- To backport a non-breaking PR to the current release branch (`release-0-14`), add the `backport v0.14` label before merging. `backport.yml` runs on the push to `main`, reads the labels then, and opens a cherry-pick PR for each `backport vX.Y` label; a label added after the merge does nothing. The older `status: backport …` labels trigger nothing.
