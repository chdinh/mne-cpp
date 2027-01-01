# MNE-CPP agent guide

**User experience is the top product priority.** Make MNE-CPP beautiful and a pleasure to use, from the first
website visit to the code researchers write every day. Start with the user's task. Use the
same scientific terms, units and visual conventions across the API, applications, examples and website.

**Scientific correctness is non-negotiable.** Correctness defects preempt other work.
Optimize runtime next, then compile time. Never trade numerical accuracy or runtime speed for a faster build.

The [3.0 requirements and decisions](doc/dev-notes/v3.0.0-requirements.md) are authoritative. Search by ID
(`T11.3`, `D45`). Never read the whole file. Preserve acceptance criteria and explicit deferrals.
Consult [conventions and templates](doc/website/docs/development/contr-style.mdx) only as needed.

## Design from the user's side

- **Library** — Write the call site first. Make idiomatic C++ readable to NumPy and MNE-Python users.
  Keep formulas visible, e.g. `const auto residual = y - A * x;`. Make units, shapes and ownership clear.
- **Apps and figures** — Inspect at the intended size. Where does the eye go first?
  Can someone read the units, navigate by keyboard and recover from errors without losing work?
  Check hierarchy, typography, spacing and contrast in empty, loading and populated views.
- **CLI** — Try a mistake. Does the message explain how to fix it? Check defaults, units and exit codes.
  Separate progress from JSON and validate real results against the schema.
- **Docs** — Follow the links, run the example and check that it delivers what the page promises.

## Test user journeys through MCP

Exercise the application's command registry through `mne_mcp`. Run affected MCP contract tests. Give scenarios
in `src/tests/workflows/` observable outcomes. After “Mark EEG 001 as bad”, check the list, visible mark and undo.

1. [Replay the journey](doc/website/docs/development/writingtest.mdx#live-mcp-journeys) with sample data or
   a simulator. Inspect screenshots, values, placement and saved files. Refusals must leave state intact.
   Only operators grant access.
2. [Test discoverability](doc/website/docs/development/writingtest.mdx#agent-runner) with `scripts/workflows/run_agent.py`.
   Withhold reference commands. Supply goals and files. Use retries and dead ends to improve defaults
   and recovery. Report unjudged steps separately. Keep human usability tests.

```bash
python3 scripts/workflows/run_scenarios.py --bin out/Release/bin --out build/journeys --scenario mne-browse/live-journey
```

## Verify the science (D45)

- Verify against MNE-Python where applicable, otherwise an analytical reference.
  Add a regression that exposes the defect. Never loosen tolerances, baselines or gates.
- Check values, units, sampling clocks, event offsets and channel order. Verify peak time, vertex, anatomical
  label and MRI position. Distinguish vertex, source, cluster and label IDs.
- Check device, head and MRI frames and transform direction. Treat missing or mismatched transforms,
  off-mesh sources and empty clusters as errors.
- Inspect every figure against expected anatomy. On sample data, check auditory responses on the superior
  temporal gyrus, visual responses along the calcarine cortex and sensors over the helmet region of the scalp.

## Keep native C++23 expressive and fast

- `Matrix` and `Vector` own data. Borrow operands with `MatrixView` or `VectorView`. Use `std::span` for samples
  or indices. `VectorView<T>` aliases `std::span<T>`. Avoid consumer-specific adapters and conversion wrappers.
- For `n > 1` centred real observations in columns, write `X * X.T() / (n - 1)`. Use `.H()` for conjugate transpose.
- Keep Eigen and its bridge private to math implementation files. Never expose them in SDK headers or use
  the bridge in other libraries, apps, tools, examples or tests. Keep Qt behind the UI backend boundary.
- Validate dimensions, strides, capacities and lifetimes. Preallocate kernels and queues. Real-time callbacks
  must never allocate, lock, block or log. Surface gaps and overruns explicitly.
- Compare identical workloads before and after. Measure tail latency, allocations and dropped samples at
  the target rate. Measure rebuild cost. Keep public headers small and self-contained.

## Reduce dependencies and preserve evidence

- Prefer standard C++ and existing libraries. Link only what each target uses. Never add
  transitive dependencies for convenience. Remove unused dependencies and isolate optional backends.
- Before replacing validated code, compare accuracy, failure modes, performance and maintenance cost.
  Get maintainer agreement on library or dependency changes after reviewing layers, SDK, ABI and build cost.
- For [Class III device projects](doc/website/docs/development/medical-device.mdx), trace safety requirements
  and risk controls to tests. Keep SOUP and the generated SBOM current. MNE-CPP itself is not certified.

## Work in focused steps

Check branch and local edits. Read the relevant header and a caller. Use
`rg --no-ignore-dot` for hidden evidence and fixtures. Never dump recordings, oracle JSON or whole logs.

Use `dev.py` instead of raw build and test output. Batch related edits. Start with affected targets.
Read only summaries, distinct diagnostics and skips. Search `dev-build.log` or `dev-test.log` as needed.

```bash
./init.sh                                       # Only for a new build tree
python3 scripts/data/link_test_data.py --check  # Before data-dependent tests
python3 scripts/build/dev.py build test_core_info
python3 scripts/build/dev.py test '^test_core_info$'
python3 scripts/quality/check_format.py --list  # Includes untracked files
python3 scripts/quality/check_format.py         # clang-format==21.1.8
python3 scripts/build/dev.py check              # Add --unit-tests for script tests
```

- Select builds via `-B <dir>` or `MNE_BUILD_DIR`. Limit diagnostics with `-n 5`. One build per directory.
  Never edit headers mid-build. Fix warnings at source on MSVC, GCC, Clang, Apple Clang and Emscripten.
  Keep portable fallbacks.
- Preserve the test-data link's skip-worktree flag. Without it, resets, checkouts or stashes can replace
  the link with an empty directory and tests may silently skip. Confirm the intended tests ran.
- Never hand-edit generated API or example pages. Regenerate affected pages and command references from source.
- Review the diff and test affected consumers. Report failures, skips and unverified work. Check the current
  SHA and evidence before declaring a gate passed.

## Keep changes consistent

- Apps, tools and examples include one access header per library, e.g. `<mne/core/core.h>`. Libraries and
  tests include exact unit headers. Use `check_format.py --fix` only if `--list` shows just your
  files. Preserve `//====` separators and avoid unrelated formatting.
- Use `MyClass`, `myFunction`, `my_function` for free functions, `m_typeMeaningfulName` and `<MODULE>_<FILE>_H`
  guards. Document APIs with Doxygen and `@since` from `src/CMakeLists.txt`.
- Follow the [SPDX template](doc/website/docs/development/contr-style.mdx#file-header). Use `MNE-CPP Authors`
  for copyright. Use only the requesting contributor's identity for commits and new files, including scripts
  and build files. Check `git -c user.useConfigOnly=true var GIT_AUTHOR_IDENT`. Ask if missing or mismatched.
- Preserve prior credits. A file byline or rewrite does not establish sole authorship. Credit contributors across
  generations using project histories and original papers.
- Target `staging`. Prefix commits and PR titles with `FIX:`, `ENH:`, `MAINT:`, `DOC:`, `TEST:` or `CI:`.
  Never append co-author trailers.
