# MNE-CPP agent guide

**User experience is the top product priority.** Make MNE-CPP beautiful and a pleasure to use, from the first
website visit to the code researchers write every day. Start with the task someone wants to finish. Carry the
same scientific language, units and visual conventions from the example to the application and the API.

**Scientific correctness is non-negotiable.** A wrong result takes priority over features, schedules and
every other gate. Once the science is right, optimize runtime, then compile time. Measure both.

## Design from the user's side

- **Library** — Write the call site first. A researcher familiar with NumPy and MNE-Python should recognize
  the formula in idiomatic C++, e.g. `const auto residual = y - A * x;`. Make units, axes and ownership clear.
- **Apps and figures** — Look at the rendered result at its intended size. Where does the eye go first?
  Can someone read the units, find the next action by keyboard and recover from an error without losing work?
  Check hierarchy, typography, spacing and contrast in empty, loading and populated views.
- **CLI** — Read the command and its output. Try a mistake. The error should tell the user how to fix it.
  Check defaults, units and exit codes. Keep progress separate from JSON and validate real results against the schema.
- **Docs and examples** — Follow the links, run the example and check that it delivers what the page promises.

## Test user journeys through MCP

Use the application's command registry and `mne_mcp` to exercise the same operations a person uses.
Run the affected MCP contract tests. Give each scenario in `src/tests/workflows/` a goal and observable
outcomes. For example, after “Mark EEG 001 as bad”, check the channel list, the visible mark and undo.

1. **Verify behavior.** [Replay the journey](doc/website/docs/development/writingtest.mdx#live-mcp-journeys)
   with sample data or a simulator. Inspect screenshots, numerical results, placement and saved files.
   Check that a refused action leaves state intact. Only the operator can grant access.
2. **Test discoverability.** Give the [agent runner](doc/website/docs/development/writingtest.mdx#agent-runner)
   (`scripts/workflows/run_agent.py`) the goal and files without reference commands. Use retries and dead ends
   to improve names, defaults and recovery. Add a regression for each fix. Report unjudged steps separately.
   Automated checks complement usability testing with people.

```bash
python3 scripts/workflows/run_scenarios.py --bin out/Release/bin --out build/journeys --scenario mne-browse/live-journey
```

## Verify the science (D45)

- Establish the expected result independently. Compare with MNE-Python where applicable, otherwise use an
  analytical reference. Add a regression that exposes the defect. Never loosen tolerances, baselines or gates.
- Check values, physical units, sampling clocks, event offsets and channel order. For source estimates verify
  the peak time, vertex, anatomical label and MRI position. Keep vertex, source, cluster and label IDs distinct.
- Identify device, head and MRI frames before combining positions. Check transform direction. Treat missing
  or mismatched transforms, off-mesh sources and empty clusters as errors.
- Inspect every figure against expected anatomy. For the sample data, check auditory responses on the superior
  temporal gyrus, visual responses along the calcarine cortex and sensors over the helmet region of the scalp.

## Keep native C++23 expressive and fast

- Choose types by meaning. `Matrix` and `Vector` own data. Borrow operands with `MatrixView` or `VectorView`.
  `VectorView<T>` aliases `std::span<T>`. Use the former for a vector in a formula, the latter for a buffer of samples.
  For `n > 1` centred real observations in columns, write `X * X.T() / (n - 1)`. Use `.H()` for conjugate transpose.
- Keep Eigen private to math implementation files and Qt behind the UI backend boundary. Keep SDK
  headers small and self-contained. Link only what each target uses.
- Validate dimensions, strides, capacity arithmetic and buffer lifetimes at boundaries. Preallocate kernels
  and queues. Real-time callbacks must never allocate, lock, block or log. Surface gaps and overruns explicitly.
- Measure before and after on the same workload. For streams, include tail latency, allocations and dropped
  samples at the target rate. For shared headers, measure rebuild cost. Fix warnings at their source on MSVC,
  GCC, Clang, Apple Clang and Emscripten. Keep a portable path for platform-specific optimizations.

## Reduce dependencies and preserve evidence

- Prefer the standard library and existing MNE-CPP code. Remove unused dependencies and isolate optional
  backends. Before replacing a validated component, compare accuracy, failure modes, performance and
  maintenance cost. Get maintainer agreement on library or dependency changes, including SDK and ABI impact.
- For use in Class III device projects, follow the [medical device process](doc/website/docs/development/medical-device.mdx).
  Trace safety-relevant changes from requirement and risk control to test evidence. Keep the third-party
  inventory (SOUP) and generated SBOM current. Never imply that MNE-CPP itself is certified.

## Work in focused steps

Check the worktree, branch and existing edits. For 3.0, search the [requirements and decisions](doc/dev-notes/v3.0.0-requirements.md)
by task or decision ID. Preserve acceptance criteria and explicit deferrals. Read the relevant header and a
caller before the implementation. Use [conventions and templates](doc/website/docs/development/contr-style.mdx) as needed.

- Libraries live in `src/libs/mne/<lib>`, consumers in `src/apps`, `src/tools/<group>` and `src/examples`,
  tests in `src/tests/test_<unit>`. Find checks in `scripts/quality` and comparisons in `scripts/parity`.
- Use `rg --no-ignore-dot` for release evidence, generated pages or test fixtures hidden by `.ignore`.
  Never dump recordings, oracle JSON or whole logs. Batch related edits.

Use `scripts/build/dev.py` instead of raw CMake, Ninja or CTest output. Build and test the affected targets
first. Read the summary, distinct warnings, errors and skipped checks. Search `dev-build.log` or `dev-test.log`
in the build directory only for details the summary omits.

```bash
./init.sh                                       # Only for a new build tree. Default build/developer-dynamic
python3 scripts/data/link_test_data.py --check  # Before trusting data-dependent tests
python3 scripts/build/dev.py build test_core_info
python3 scripts/build/dev.py test '^test_core_info$'
python3 scripts/quality/check_format.py --list  # Includes untracked files under src/ except src/3rdparty/
python3 scripts/quality/check_format.py         # Pin clang-format==21.1.8
python3 scripts/build/dev.py check              # Static Quality checks. Add --unit-tests for script tests
```

- Replace the example target and regex with yours. Select a tree via `-B <dir>` after `build` or `test`, or set
  `MNE_BUILD_DIR`. Use `-n 5` to limit diagnostics. Run one build per directory and leave headers untouched
  during compilation.
- Preserve the test-data link and its skip-worktree flag. Confirm the intended tests ran. Cover affected
  consumers and regenerate API pages, examples and command references from their sources.
- Review the diff. Report what changed, what passed, what skipped or failed and what remains unverified.
  Verify the current SHA and evidence before declaring a gate passed.

## Keep changes consistent

- Apps, tools and examples include one access header per library, e.g. `<mne/core/core.h>`. Library code and
  tests include exact unit headers. Run `check_format.py --fix` only if every listed file belongs to this task.
  Otherwise isolate the change first. Preserve `//====` separators and avoid unrelated formatting.
- Use `MyClass`, `myFunction` for members, `my_function` for free functions, `m_typeMeaningfulName` for fields
  and `<MODULE>_<FILE>_H` guards. Document APIs with Doxygen and `@since` from `src/CMakeLists.txt`.
- Follow the [SPDX header template](doc/website/docs/development/contr-style.mdx#file-header).
  Use `MNE-CPP Authors` for copyright. Use only the requesting contributor’s name and email for commits
  and new file bylines, including scripts and build files. Check `git -c user.useConfigOnly=true var GIT_AUTHOR_IDENT`.
  Ask if missing or mismatched. Preserve prior credits and cite project histories and original papers.
- Target `staging`. Prefix commits and PR titles with `FIX:`, `ENH:`, `MAINT:`, `DOC:`, `TEST:` or `CI:`.
  Never append co-author trailers.
