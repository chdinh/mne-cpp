# Acquisition comparison, 31 December 2026

This partial T3.11 comparison covers software sources on a shared Windows x64
Intel Core i7-8700K. It does not qualify hardware, transport latency to a participant
or other platforms. The 15-second runs were consecutive and had no CPU affinity pinning.
The local run ID was `1798755635859400-8a5da8fd`, using the `fac2d4054f` build
with the acquisition changes through `33f3ef629e` in the timing worktree.

BrainFlow 5.23.0 used the synthetic board with 32 channels at 250 Hz. The comparison
measured host UTC minus board timestamp and checked the package counter, monotonic
timestamps and finite samples. The LSL comparison used two-sample pushes of eight
float64 channels at 1,000 Hz with one inlet and outlet per implementation. The
vendor pair used liblsl 1.18.0.b6 (`d7f892d7`, pylsl 1.18.6). LSL age ran from
just before submission to consumer wake on the steady clock. Each payload index
was checked and the final queue drained.

## Observations

Age percentiles use nearest rank after one warm-up sample. Jitter is the mean
absolute change in successive ages. Times are milliseconds except process CPU in
seconds. LSL CPU includes both endpoints. Opening in MNE-CPP includes device lookup,
metadata and initial clock calibration. Vendor startup excludes explicit DLL loading
and outlet construction. The vendor LSL client did not request clock calibration.
First-frame consumer line counts exclude the producer, headers, dynamic symbol
lookup, shared assertion helper and standalone braces.

| Source | Client | Hz | Lost | p50 | p95 | p99 | p99.9 | Jitter | Open to first | Start to first | CPU s | Lines |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| brainflow | mne_acq | 249.757 | 0 | 1.310 | 2.924 | 7.773 | 12.769 | 0.333 | 43.557 | 2.309 | 0.750 | 10 |
| brainflow | vendor | 249.860 | 0 | 1.217 | 6.099 | 16.117 | 23.409 | 0.384 | 11.993 | 10.147 | 0.469 | 14 |
| lsl | mne_acq | 998.376 | 0 | 0.280 | 5.463 | 14.234 | 21.378 | 0.060 | 1018.236 | 978.716 | 0.484 | 10 |
| lsl | vendor | 999.995 | 0 | 0.152 | 1.571 | 10.805 | 36.447 | 0.119 | 24.503 | 16.894 | 1.219 | 12 |

Vendor runs were `brainflow-2026-12-31T22:19:18.787080+00:00` and
`lsl-2026-12-31T22:19:34.021368+00:00`. Early three-second smoke runs fell
below the required rates at 239.8 Hz for BrainFlow and 194.5 Hz for LSL. These
short-run failures remain visible even though both 15-second pairs met the rate gate.

## Work items and subsequent checks

- BrainFlow needs repeat measurements and improvements in achieved rate, CPU,
  opening time and median age.
- LSL needs repeat comparisons for achieved rate, both startup times and p50,
  p95 and p99 age. The later clock-service change reduced start to first block
  to 26.78 ms in a single LSL trial. Repeat the paired experiment with equivalent
  clock correction before drawing a conclusion.
- An isolated Windows LSL build (`2bcbd6399c` with acquisition changes through
  `1a071cd126`) received 600,018 frames in 600.033 s with zero losses,
  overruns or mismatches. A separate gap run reported exactly 257 of 257 injected
  samples in one gap. Its unpaced rate is excluded from throughput evidence.
- GCC 16.1 ThreadSanitizer on Ubuntu 24.04 in WSL reported concurrent
  `DataBuffer::add_data` and `DataBuffer::get_data` in the prebuilt Linux
  BrainFlow libraries. A standalone C++ consumer linked only to the vendor
  library reproduced this report on 5.23.0 and 5.24.0 with board −1.
  The consumer prepared the board, started an 8,192-frame buffer, then queried
  the count and drained the available frames every 4 ms.
- The [buffer](https://github.com/brainflow-dev/brainflow/blob/5.23.0/src/utils/data_buffer.cpp)
  and its [acquire/release spin lock](https://github.com/brainflow-dev/brainflow/blob/5.23.0/src/utils/inc/spinlock.h)
  matched byte for byte between both release tags, including the buffer header.
  A second test compiled that unchanged buffer as a separate shared library. One
  producer submitted 65,536 frames of 32 consecutive doubles to an 8,192-frame
  buffer, pausing at 8,000 pending frames. One reader drained at most 17 frames
  per call. Instrumenting the consumer alone reproduced the sanitizer report in
  the buffer copy. Instrumenting both sides passed five repetitions and verified
  every value. This points to synchronization invisible across the uninstrumented
  binary boundary. The full vendor library still needs an instrumented run.
  No suppression is used.
- Repeat on the supported runtime range, physical devices and other platforms.
  Independent hardware clocks and full end-to-end loop measurements remain open.
