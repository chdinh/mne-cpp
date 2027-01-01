# Agent Instructions

Guidance for coding agents working in this repository. [contr-style.mdx](doc/website/docs/development/contr-style.mdx)
has the full conventions and templates; read the part you need, when you need it. The
[3.0 requirements and decisions](doc/dev-notes/v3.0.0-requirements.md) are authoritative for 3.0: search that file for
the task or decision (`T11.3`, `D45`), do not read it whole. Recheck the current SHA and evidence before claiming a
gate has passed.

## Commands

```bash
./init.sh                                          # configure once, into build/developer-<linkage>
python3 scripts/build/dev.py build test_core_info  # BUILD OK, or the first distinct errors with file and line
python3 scripts/build/dev.py test '^test_core_'    # TEST OK, or the failed checks; names skipped test functions
python3 scripts/quality/check_format.py --fix      # clang-format 21.1.8 and include sections of changed files
python3 scripts/build/dev.py check                 # every static gate of CI, prints only what fails
```

- Use `dev.py` instead of raw `cmake --build`, `ninja` or `ctest`: it removes progress, notes and template
  backtraces and keeps the full log in the build directory. Search that log, do not print it.
- While iterating, build and run only the affected targets. Run everything the change can affect before you finish.
- One build at a time per build directory. Do not edit headers while a build of the same tree runs.
- Warnings are errors to fix at their source, not to suppress. MSVC, GCC, Clang, Apple Clang and Emscripten all build
  this code.
- Search by symbol and read the header before the implementation. [.ignore](.ignore) hides generated pages, release
  evidence and test oracles from `rg`; add `--no-ignore-dot` when you need them. Never print `.fif`, `.edf`, oracle
  JSON or whole logs.

## Where things are

| Path | Contents |
|---|---|
| `src/libs/mne/<lib>/` | Libraries: `base` `math` `core` `io` `fs` `mri` `channels` `dsp` `fwd` `inv` `connectivity` `stats` `ml` `acq` `engine` `network` `viz` `mna` `pybridge` |
| `src/apps/`, `src/tools/<group>/`, `src/examples/` | Applications, command-line tools, examples |
| `src/tests/test_<lib>_<unit>/` | One CTest target per directory, named like it |
| `scripts/quality/`, `scripts/parity/` | Gates with their `*_policy.json`, comparison with MNE-Python |
| `doc/website/docs/` | Website; `docs/api/` and the example pages are generated, never edit them |

After changing a public header, an example or a tool's options, regenerate what depends on it; `dev.py check` names the
command.

## Scientific correctness

Non-negotiable, above features, schedules and every other gate (D45). A change is not done until its results are
verified, and a correctness defect preempts other work. Passing builds and tests are not enough:

- Compare results with MNE-Python where it has a counterpart, including where they land (peak vertex, label, MRI
  position), not only matrices; elsewhere use a closed form. Never loosen a tolerance or baseline to pass.
- Look at every figure you produce and check it against the expected anatomy (auditory responses on the superior
  temporal gyrus, visual responses on the calcarine cortex, sensors over the helmet region of the scalp).
- Treat warnings about placement as errors: sources off the mesh, empty clusters, missing or mismatched coordinate
  transforms.
- Keep vertex indices, source indices and cluster or label ids apart, and know the coordinate frame (device, head,
  MRI) of every position you combine.
- Tests that need data skip when `resources/data/mne-cpp-test-data` is empty. Run
  `python3 scripts/data/link_test_data.py --check` before trusting a test run. A link made by that script is marked
  skip-worktree; without the mark `git reset --hard`, `git checkout -- .` and `git stash` replace it with an empty
  directory.

## Priorities

**User experience is the top product priority**: part of the work, not a polish pass before release. Review the task
as its user:

- Library: expressive, idiomatic C++ that researchers who know Python, NumPy and MNE-Python can read. Start with the
  call site: familiar scientific names, explicit units and shapes, no conversion boilerplate around the formula.
- CLI: predictable defaults, explicit units, actionable errors. Read the command and its output.
- Website, docs, examples: follow the links, run the example, check that the result is what the page promises.
- Applications and figures: inspect the rendered result for hierarchy, typography, spacing and accessibility, and the
  path through loading, empty states, errors and recovery. Use the same scientific terms everywhere.

Engineering trade-offs, in this order: scientific correctness (values, units, timing, placement), runtime performance
(measure representative workloads, allocations and latency on real-time paths), compile time (small public headers).

## Code rules

- **Libraries:** prefer an existing library or a subdirectory of it. Adding or removing a library or a third-party
  dependency needs the maintainer's agreement first.
- **Linear algebra:** native C++23 `Matrix`/`Vector` own mathematical objects, `MatrixView`/`VectorView` borrow them,
  `std::span` borrows samples, indices and buffers (`VectorView<T>` is an alias of it: choose the clearer spelling). No
  consumer adapters. Eigen stays private to math implementation files: not in other libraries, tools, examples, tests or
  new SDK headers. Write offline formulas as expressions (`y - A * x`, `X * X.T() / (n - 1)` for centred real samples,
  `.H()` where the transpose must conjugate); use preallocated kernels on real-time paths, which neither allocate nor lock.
- **Includes:** examples, tools and applications include one access header per library (`#include <mne/core/core.h>`);
  library code includes the exact header of each class, never another library's access header; tests include the headers
  of the unit they test. `check_format.py --fix` writes the section banners; keep `//====` lines as they are.
- **Naming:** classes `MyClass`, member functions `myFunction`, free functions `my_function`, members
  `m_typeMeaningfulName`, guards `<MODULE>_<FILE>_H`. Document new APIs with Doxygen including `@since` (the version in
  `src/CMakeLists.txt`).
- **New files** start with the SPDX header; copy it from a recent neighbour (`@file`, `@author`, `@since`, `@date`,
  `@brief`; copyright holder `MNE-CPP Authors`). The author is the requesting contributor only, also in scripts and build
  files: take it from `git -c user.useConfigOnly=true var GIT_AUTHOR_IDENT`, and ask if it is missing or someone else's.
- **Credit:** keep existing contributors' credits when editing their work. In project, application and release histories,
  credit contributors across generations from the project's credits and the original papers; a byline or the latest
  rewrite does not establish sole authorship.
- No formatting-only changes to unrelated code.

## Commits

Prefix commit messages and PR titles with `FIX:`, `ENH:`, `MAINT:`, `DOC:`, `TEST:` or `CI:`; target `staging`. Commit
with the contributor's own Git identity. Never append co-author trailers.
