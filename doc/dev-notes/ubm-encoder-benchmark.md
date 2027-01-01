# Universal Brain Model encoder in MNE-CPP: parity and benchmark (T20.6, part 1)

Measured on 11 December 2026. Every number below was measured as described; nothing is estimated.

## What was measured

- **Models.** The eight encoders of Meta FAIR's Universal Brain Model (`universal_brain` 0.1.1; xtiny, tiny, small, base;
  EEG and MEG) exported to ONNX by `scripts/ml/export_ubm_onnx.py` (torch 2.15.0, opset 21, environment
  `scripts/ml/ubm_lock.json`) with `neuraltrain`'s deterministic random initialisation (seed 33). The released weights
  (CC-BY-NC-4.0) were not downloaded. These measurements do not qualify the released weights. A person must obtain
  the files under their own licence (D53); use `export_ubm_onnx.py --weights <local-folder>` with the matching
  pinned configuration. Keep the original files, conversions and any licence records outside the repository.
- **Reproducibility (26 December).** Torch included local file paths and line numbers in node diagnostics. The
  exporter now removes those diagnostics but preserves the graph and model-level provenance. Regenerating the
  eight seeded exports changed only their byte sizes and SHA-256 entries in the parity fixture, not the reference
  tensors or tolerances. The generator writes local measurements to `<out>/generated-ubm-encoder-oracle.json`
  by default. Use `--oracle-out <scratch.json>` to choose another location.
- **Shapes.** Batch 1, one 8-s window (1600 samples at 200 Hz), 129 channels for EEG and 306 for MEG (the channel counts
  of pretraining; fewer channels are padded, as in pretraining): 2064 or 4896 tokens plus 4 registers per window.
- **Runtime.** ONNX Runtime 1.31.0 (the pinned build of `src/3rdparty/onnxruntime`) through `InferenceBackendRegistry`
  and `UniversalBrainEncoder` (`mne_ml`, `mne_ml_onnx`), buffers bound once (`InferenceModel::bind()`), the CPU
  execution provider with 1 or 4 intra-op threads, and the Core ML execution provider (ML program, CPU and GPU, float32).
- **Harness.** `ex_ubm_encoder --runs N` (`DurationHistogram` of `mne_base`: p50, p99, p99.9 within 1/128) on inputs of
  the model's shape, after 10 untimed runs, one process per configuration so that the peak resident memory
  (`peak_memory_bytes()`) is the model's; driven by `scripts/ml/benchmark_ubm.py`.

## Machine

| | |
|---|---|
| Computer | MacBook Air (Mac16,12), Apple M4: 4 performance and 6 efficiency cores, 16 GB |
| System | macOS 27.2.1 (26B131) |
| Compiler | Apple clang 21.0.0, Release (`-O3`) |
| ONNX Runtime | 1.31.0, CPU and Core ML execution providers |
| Load | The machine was shared with other builds and test runs: the 1-minute load average is listed per row (10 cores). The numbers are upper bounds for a quiet machine; the p99 and p99.9 show the other load as much as the encoder. |

## Numerical equivalence with PyTorch

`test_ml_ubm_encoder_python` on the four 8-s windows of the MNE sample data of the preprocessing oracle
(`sample_audvis_raw.fif`), tokens compared index by index (channel-major), maximum over all tokens:

| Size | Modality | ONNX Runtime CPU, same inputs: max abs / max rel | C++ preprocessing (UniversalBrainPreprocessor): max abs / max rel | Core ML, same inputs: max abs / max rel |
|---|---|---|---|---|
| xtiny | EEG | 1.73e-6 / 5.17e-7 | 8.76e-6 / 2.62e-6 | 3.41e-4 / 1.02e-4 |
| tiny | EEG | 1.91e-6 / 5.53e-7 | 8.75e-6 / 2.53e-6 | 3.62e-4 / 1.05e-4 |
| small | EEG | 2.09e-6 / 6.28e-7 | 9.06e-6 / 2.73e-6 | 3.59e-4 / 1.08e-4 |
| base | EEG | 2.38e-6 / 6.83e-7 | 8.90e-6 / 2.55e-6 | 4.00e-4 / 1.15e-4 |
| xtiny | MEG | 2.03e-6 / 5.58e-7 | 1.99e-5 / 5.48e-6 | 3.68e-4 / 1.01e-4 |
| tiny | MEG | 1.91e-6 / 5.40e-7 | 2.29e-5 / 6.48e-6 | 3.43e-4 / 9.72e-5 |
| small | MEG | 2.38e-6 / 6.49e-7 | 2.05e-5 / 5.58e-6 | killed (SIGKILL, see below) |
| base | MEG | 2.86e-6 / 7.03e-7 | 2.32e-5 / 5.71e-6 | not run |

1 - cosine per token stays below 1.6e-13 (same inputs), 8.7e-12 (C++ preprocessing) and 4.7e-10 (Core ML). The C++
preprocessing gives the reference's signals (0 for EEG, 1.1e-13 for MEG) and positions within float32 rounding (7.5e-9
m EEG, 1.2e-7 m MEG), which the position embedding amplifies to the differences of that column. Core ML rescales each
token by about 1e-4 (its RMS norm in reduced precision) and keeps its direction. ONNX Runtime in Python agrees with the
C++ runtime (`ubm_encoder_oracle.json`: 1.7e-6 to 2.9e-6).

## Latency and memory at batch 1

`scripts/ml/benchmark_ubm.py`, 06:33 to 08:32 CET; one 8-s window per run (EEG 129 channels, MEG 306 channels):

| Size | Modality | Device | Threads | Runs | p50 ms | p99 ms | p99.9 ms | Peak MiB | Load s | Load average before / after |
|---|---|---|---|---|---|---|---|---|---|---|
| xtiny | EEG | CPU | 1 | 200 | 616.56 | 717.23 | 788.80 | 347 | 0.22 | 17.8 / 22.4 |
| xtiny | EEG | CPU | 4 | 200 | 413.14 | 509.61 | 557.62 | 343 | 0.14 | 22.4 / 25.7 |
| xtiny | EEG | CoreML | 1 | 200 | 320.86 | 497.03 | 530.58 | 1006 | 4.35 | 25.7 / 37.1 |
| xtiny | EEG | CoreML | 4 | 200 | 259.00 | 413.14 | 526.39 | 969 | 3.71 | 37.1 / 25.4 |
| tiny | EEG | CPU | 1 | 100 | 784.33 | 985.66 | 1161.04 | 523 | 0.20 | 25.4 / 14.3 |
| tiny | EEG | CPU | 4 | 100 | 583.01 | 725.61 | 780.80 | 508 | 0.15 | 14.3 / 10.4 |
| tiny | EEG | CoreML | 1 | 100 | 3506.44 | 6610.22 | 7818.18 | 1514 | 3.33 | 10.4 / 20.8 |
| tiny | EEG | CoreML | 4 | 100 | 4076.86 | 5603.59 | 5843.97 | 1317 | 13.78 | 20.8 / 26.4 |
| small | EEG | CPU | 1 | 50 | 2139.10 | 2399.14 | 2399.14 | 1188 | 0.46 | 26.4 / 51.5 |
| small | EEG | CPU | 4 | 50 | 1317.01 | 1647.73 | 1647.73 | 966 | 0.35 | 51.5 / 41.8 |
| base | EEG | CPU | 1 | 20 | 6945.77 | 31809.60 | 31809.60 | 1522 | 1.05 | 41.8 / 41.6 |
| base | EEG | CPU | 4 | 20 | 4009.75 | 8657.04 | 8657.04 | 1738 | 2.70 | 41.6 / 65.5 |
| xtiny | MEG | CPU | 1 | 50 | 2969.57 | 9990.30 | 9990.30 | 1307 | 0.50 | 65.5 / 97.2 |
| xtiny | MEG | CPU | 4 | 50 | 1619.00 | 3640.66 | 3640.66 | 1342 | 1.29 | 97.2 / 70.2 |
| tiny | MEG | CPU | 1 | 30 | 5469.37 | 6408.90 | 6408.90 | 2044 | 0.36 | 70.2 / 37.3 |
| tiny | MEG | CPU | 4 | 30 | 3808.43 | 4524.42 | 4524.42 | 1890 | 0.27 | 37.3 / 44.5 |
| small | MEG | CPU | 1 | 10 | 29930.55 | 46439.33 | 46439.33 | 3143 | 0.57 | 44.5 / 27.2 |
| small | MEG | CPU | 4 | 10 | 18119.39 | 24024.97 | 24024.97 | 3091 | 0.41 | 27.2 / 43.4 |
| base | MEG | CPU | 1 | 5 | 66303.56 | 66840.43 | 66840.43 | 5582 | 0.92 | 43.4 / 13.1 |
| base | MEG | CPU | 4 | 5 | 49660.56 | 71403.83 | 71403.83 | 6122 | 0.66 | 13.1 / 14.3 |

p99.9 needs 1000 runs to mean what it says; with fewer runs it is the largest of them (the runs column). Load s: loading
and binding the model (Core ML compiles it). Peak MiB: peak resident memory of the process, about 12 MiB before the
model was loaded.

The load of the shared machine moves these numbers by up to a factor of three: short runs of the same configurations at
a load average of about 20 gave p50 0.61 s (EEG xtiny), 1.08 s (EEG tiny), 2.02 s (EEG small), 4.28 s (EEG base), 2.23 s
(MEG xtiny), 5.07 s (MEG tiny), 10.7 s (MEG small) and 90.7 s (MEG base) on one core (5 runs; 3 for small MEG and the
base sizes).

Core ML beyond the rows above, measured with 5 runs after 2 warm-up runs: MEG xtiny p50 40.0 s, EEG small p50 48.0 s.
MEG small on Core ML did not finish: in the parity test the process ended without a result, in the example it was
killed by the system (SIGKILL, exit 137), most likely for memory (16 GB; the same model peaks at 3.1 GiB on the CPU). Core ML takes 340 of the 362 nodes
of MEG xtiny in 10 partitions and 597 of the 625 nodes of MEG small in 16; why it is slow beyond EEG xtiny was not
investigated.

## Conclusions for the default backend

- The CPU is the default on this Mac; the manifest lists the CPU only. Core ML runs the files correctly (within 4e-4)
  but is faster only for EEG xtiny (p50 0.32 s against 0.62 s on one core) and seconds to minutes slower for everything
  else; MEG small ran out of memory on it.
- Real time in T20.7 (an 8-s window every 4 s or more often) fits on one core for EEG xtiny, tiny and small (p99 0.72,
  0.99 and 2.4 s), and with four threads for MEG xtiny (p99 3.6 s); EEG base, MEG tiny and larger are offline sizes on
  this machine. The cost is the attention over all tokens of a window, quadratic in channels x 16: MEG's 4896 tokens
  cost about four times EEG's 2064 at the same size.
- Peak memory grows with the attention matrices, from 0.35 GiB (EEG xtiny) to 6 GiB (MEG base); this also bounds the
  batch size offline.
- Next: the same harness for ExecuTorch (T20.2) and MNN (T20.3), and an attention that the runtime fuses (the export
  writes it as matrix products and a softmax).

## Power

Not measured: on macOS it needs administrator rights, which the benchmark did not have. To measure it, run beside
`scripts/ml/benchmark_ubm.py`:

    sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 100 -o power.txt

and take the mean package power during each configuration's timed runs; the energy per window is the mean power times
the mean latency, less the idle power measured before.

## Pretrained xtiny offline check

26 December 2026, Meta FAIR `facebook/universal-brain-xtiny`, CC BY-NC 4.0, converted locally to EEG and MEG ONNX
with `scripts/ml/export_ubm_onnx.py`. Checkpoint SHA-256 `57b0999d1c163b94de88ecc70562335cf16bbb06eb00045925e2d22d3e54a304`.
This is **xtiny**, not `tiny`. No weights or personal consent record are included.

`analyze.ubm.decode` used the full sample recording (first sample 25800, 600.614990234375 Hz), eight training
events and four later test events on separate filtered intervals, with median and scale fitted on training alone.
MNE-Python 1.13.2 verified stimulus codes, channel order and timing. Against PyTorch and float64 pooling, the
maximum absolute embedding errors were 9.74e-7 or less for EEG (60 channels) and 1.89e-6 or less for MEG (306).
Independent equal-prior shrinkage LDA agreed on all predictions. Two runs produced byte-identical frozen probes.

| Original samples | 110574 | 116527 | 121800 | 127705 | Correct |
|---|---:|---:|---:|---:|---:|
| Stimulus ID | 1 | 2 | 3 | 4 | — |
| EEG prediction | 4 | 2 | 1 | 3 | 1/4 |
| MEG prediction | 4 | 2 | 1 | 4 | 2/4 |

Scan reproduced all decisions and scores exactly, both from supplied embeddings and by re-encoding the raw
held-out interval with the frozen training calibration. The raw check omitted all embeddings, predictions and
accuracy from its inputs. The probe files were unchanged from the earlier runs. Browse similarity ranks matched
NumPy, and MNE-Python read back all eight predicted labels at the correct samples with attribution and licence.

In one local CPU run (one inference thread), Scan's one-time preparation took 342 ms for EEG and 1372 ms for
MEG. Window extraction, encoding and pooling took 248–287 ms per EEG event and 864–1218 ms per MEG event
(four each). The separate probe step took 1.3–7.7 µs. This path preprocesses a whole held-out interval and
uses six seconds of post-event data; these timings are not acquisition-to-decision latencies.

On 27 December 2026 the same check also ran `--ubm-stride-samples 813` (4.065 s at 200 Hz). In each modality,
16 grid contexts and four held-out events produced 19 distinct windows. The event at original sample 116527
coincided with a grid context; converting the grid anchor back to raw would have misplaced it at 116526.
All 38 windows matched the independently computed raw support, PyTorch/NumPy predictions and class scores
within the event-only tolerances. Only the four labelled events per modality contributed to accuracy. Median
CPU encoding time in that run was 244 ms per EEG window and 870 ms per MEG window. The frozen probe files
were byte-identical to those used for the previous raw replay check.

On 28 December 2026, `browse.ubm.extract` encoded the four held-out events and an extra overlapping,
unlabelled window in each modality. The inputs contained only the local encoder and its digest, the recording
clock, the interval bounds, the ordered training calibration, feature metadata and the requested samples.
Against independent PyTorch encoding and NumPy pooling, maximum absolute errors were 7.47e-7 or less for
EEG and 1.72e-6 or less for MEG. Querying each of the five windows against the other four in each modality
reproduced all 40 match positions, original samples and times, and cosine scores within 1e-5. For the first
query in each modality, native ranking with `query_sample` returned identical query and match records to
extracting and searching separately. It preserved the clock and model provenance without returning the
embedding vectors. This run used supplied predictions to create annotations. On 31 December, a separate
weight-free graph check verified direct Browse predictions on held-out sensor windows. A known 10 Hz
burst and two silent windows produced the expected labels in chronological order despite shuffled input.
The pretrained check must be rerun for this path and for the new Analyze sensor maps.

These are integration results, not evidence of useful classification accuracy. Only one second of tokens was
pooled but the encoder saw eight seconds. This does not establish tutorial parity, live sliding-window latency,
physical presentation timing or the full G20 workflows.

Run in the pinned environment with the local checkpoint, converted encoders and a **new** output directory
outside the checkout. The processor reads the local configuration; no Hub cache or download is required.

```bash
python scripts/ml/check_ubm_apps.py --bin out/Release/bin --size xtiny \
    --weights /path/to/xtiny --models /path/to/onnx/xtiny --out /path/to/new-results
```

## Seeded application and sensor map check

For a separate engineering check, replace `--weights /path/to/xtiny` in the application command
above with `--seeded`, point `--models` to the parity cache and choose a new output directory.
Use a pinned configuration already present in the local Hub cache. The checker stays offline.
Supply `--raw /path/to/sample_audvis_raw.fif` when the MNE sample is outside this checkout.
This path requires matching seed-33 model hashes and rejects pretrained metadata.

On Windows x64 on 31 December 2026, the xtiny run checked 60 EEG and 306 MEG channels
in Analyze, offline Scan and Browse. For each modality it used eight training events,
four held-out events, 19 overlapping Scan windows and five Browse search windows.
Maximum absolute differences of pooled embeddings from PyTorch were 1.28e-7 for EEG
and 6.20e-8 for MEG. All eight predictions survived FIFF annotation readback.
Random weights gave 2/4 correct for EEG and 0/4 for MEG. These counts carry no evidence of
pretrained accuracy.

For feature zero, the independent check compared channel order, MNI305 locations in metres,
event samples, every sensor value, the positive maximum and the largest magnitude. The last
of these is the initial sensor selection in Analyze. All eight largest magnitudes agreed
within 3.0e-7 in signed value. The EEG selection at sample 121,800 was negative. A check
of the positive maximum alone would have selected a different channel. The top views
were inspected with anterior up and positive X to the right. MEG sensors at the same
projected location remain separate channels.

| Original sample | EEG channel | MEG channel |
|---:|---|---|
| 110574 | EEG 051 | MEG 2211 |
| 116527 | EEG 032 | MEG 0922 |
| 121800 | EEG 053 | MEG 1241 |
| 127705 | EEG 051 | MEG 0933 |

## Supplemental Windows CPU comparison, 31 December 2026

On Windows x64 (Intel Core i7-8700K, MSVC 19.52 Release, ONNX Runtime 1.31.0 CPU, two inference
threads), two seed-33 exports from the locked environment produced identical ONNX bytes for all eight
models. The second run supplied `ubm_encoder_windows_cpu.json`. The native test read the **first** cache
and compared every token against PyTorch. As in the original experiment, each row covers four eight-second
windows. These are maximum absolute errors across all windows, with minimum cosine taken over all tokens.

| Encoder | EEG, same input | EEG, C++ input | MEG, same input | MEG, C++ input |
|---|---:|---:|---:|---:|
| xtiny | 1.73e-6 | 1.14e-5 | 1.91e-6 | 2.40e-5 |
| tiny | 1.79e-6 | 1.57e-5 | 2.18e-6 | 2.26e-5 |
| small | 2.15e-6 | 1.52e-5 | 2.38e-6 | 2.21e-5 |
| base | 2.62e-6 | 1.53e-5 | 2.26e-6 | 2.28e-5 |

Worst 1 − cosine was 1.4e-13 with the same inputs and 9.7e-12 after C++ preprocessing. Signals matched
exactly. Maximum position/feature differences were 1.49e-8 for EEG and 1.19e-7 for MEG.

A further offline regeneration on 31 December 2026 used the staged cache writer, the local pinned
configurations and the same sample recording. A byte comparison against the earlier Windows cache matched
all eight ONNX files, all twelve float32 arrays (signals, channel positions and tokens) and the parsed cache
manifest. This establishes repeatability of the seeded Windows export. The pretrained application
qualification still requires separate data and weights.

**Cross-platform mismatch remains open.** The original test rejects all eight Windows export hashes.
The Windows PyTorch build writes `+cpu` in two metadata fields, but removing those suffixes alone did
not recover the original xtiny EEG hash. MEG tiny and small PyTorch excerpts differed from the original
by 1.07267e-6 and 1.06804e-6 respectively, above the 1e-6 limit. Keep the default test for this comparison.
The explicit Windows check uses the separate pinned export hashes and PyTorch excerpts, retaining the original
window times, input and token sums, shapes, excerpt tolerance and full inference thresholds. Neither run
establishes pretrained application performance.

After generating the cache as below, run the additional comparison from the repository root in PowerShell.

```powershell
$env:MNE_CPP_UBM_PARITY_DIR = (Resolve-Path build/dev/ubm_parity).Path
out/Release/bin/test_ml_ubm_encoder_python.exe --windows-cpu
```

### Windows benchmark runner check

The runner uses the CPU by default on Windows and Linux. It reports unavailable load
averages as `null` in JSON and `n/a` in Markdown. Process peaks use the native working
set on Windows. The runner records the model hash and checks the requested device,
model identity, modality, warmup and timed counts. A missing model, backend fallback,
absent output or invalid measurement now makes the overall command fail. Inspect
`failures` in `results.json` before using any partial results.

```powershell
python scripts/ml/benchmark_ubm.py --example out/Release/bin/ex_ubm_encoder.exe --models build/win-rel/ubm_parity --out build/ubm-smoke --sizes xtiny --threads 2 --runs-scale 0.05
```

On 31 December 2026 a short check during compilation on the Windows i7-8700K
(63.9 GiB visible, ONNX Runtime CPU, two threads, seed 33, ten warmup calls)
measured the following batch-one process timings and peak working sets.

| Input | Timed calls | p50 ms | p99 ms | p99.9 ms | Peak MiB |
|---|---:|---:|---:|---:|---:|
| EEG | 10 | 692.06 | 855.86 | 855.86 | 277 |
| MEG | 3 | 2231.37 | 2428.37 | 2428.37 | 1101 |

These small samples exercise the runner and memory reporting. They cannot establish
tail latency or sustained throughput. Omit `--runs-scale`, `--threads` and `--sizes`
for the full default CPU matrix. Quiet-machine measurements and power are still open.

## Reproduce

The generator stages all requested inputs, models and measurements before publishing them. A failed
export leaves the previous cache in place. Allow disk space for a second copy while regenerating.
Use a separate output directory for a partial run. The generator rejects a subset when the output
already contains a manifest, and rejects an oracle path that aliases a model or tensor.

The parity test requires all four sizes for each of EEG and MEG. A cache generated with only a subset
of `--sizes` is useful for benchmarking but cannot establish parity. Set `MNE_CPP_UBM_PARITY_DIR` to
the complete cache if it lives outside the build tree. An absent default cache skips the test. An explicit
path with a missing manifest fails. If a model hash or PyTorch excerpt differs, compare the local measurements
with the committed `ubm_encoder_oracle.json` before investigating inference. The test only loads verified models.

    ~/.mnecpp-agent/ubmenv/bin/python src/tests/test_ml_ubm_encoder_python/data/make_ubm_encoder_oracle.py --out build/dev/ubm_parity
    ctest --test-dir build/dev -R test_ml_ubm_encoder_python                       # CPU parity
    MNE_CPP_UBM_PARITY_COREML=all ctest --test-dir build/dev -R test_ml_ubm_encoder_python   # with Core ML
    python3 scripts/ml/benchmark_ubm.py --example out/Release/examples/ex_ubm_encoder --models build/dev/ubm_parity --out build/ubm_bench

## Native 200 Hz Scan training and held-out event replay

Build the optional reference executable with the ONNX Runtime backend enabled. In the locked export
environment, supply the existing local parity cache and the full, unfiltered sample recording.

```sh
cmake --build build/dev --config Release --target scan_ubm_native_reference
python scripts/ml/check_ubm_native.py out/Release/bin/scan_ubm_native_reference \
    --models build/dev/ubm_parity --raw "$MNE_DATA/MNE-sample-data/MEG/sample/sample_audvis_raw.fif"
```

The Python driver checks the seed-33 model bytes against the original and Windows CPU pins before
inference. It creates a temporary SI stream using the preprocessing oracle's channel order and MNI305
features. It checks the FIFF channel types, SI units and coordinate frames against the recording.
MNE-Python recomputes all 60 EEG and 306 MEG sensor locations, the MEG gradient directions and
magnetometer normals. Locations tolerate 10 nm and axis components tolerate 1e-7. The checks use
the pinned fsaverage transform required by the encoder, separate from a subject-specific MRI map.
A forward-only 121-tap FIR at 80 Hz precedes sampling on a 200 Hz grid. Each tick uses the
last available input sample. The anchor is the first tick at or after the STI 014 onset plus the FIR's
60-input-sample group delay. This conversion creates a reproducible fixture. Its clock starts at zero.

Each balanced round has one context per condition, selected chronologically without overlap. Three
rounds train the calibration and probe. The fourth tests frozen predictions on the same clock, without
updating statistics. Scan receives each test context in blocks of up to 73 samples and discards old
context across omitted intervals. A decision needs six seconds of signal after its anchor.

NumPy computes the training quantiles, scales and clips each channel, averages patches four and five
over real channels, and evaluates the regularized discriminant from the within-class covariance.
Python and C++ both use ONNX Runtime for the neural network. The comparison requires every anchor and
predicted ID to agree and checks every relative score with the offline application thresholds
(`atol=0.01`, `rtol=5e-4`). This exercise cannot establish pretrained accuracy, continuous
acquisition timing, or the original export's cross-platform compatibility.

On Windows x64, the seed-33 xtiny run with MNE-Python 1.13.2 and ONNX Runtime 1.31.0 CPU
matched four held-out sample anchors and predicted IDs per modality. The maximum absolute
difference over 16 relative scores per modality was 5.514e-12 for EEG and 5.543e-12 for MEG
(rounded up). These numbers measure agreement with the independent discriminant, not accuracy
against trial labels.

## Headless Scan with a frozen native calibration

Add `--scan out/Release/bin/mne_scan` to the native check above. The driver exports the
training-only probe and ordered SI statistics to a private temporary directory. MNE-Python
writes two overlapping held-out contexts as a 1,800-sample double-precision FIFF stream
beginning at the exclusive training boundary. The checker opens the default project, replays
the stream at 200 Hz and compares every retained decision after shutdown with NumPy. It requires
both jobs in order, zero omitted predictions, an inactive live observer, no loss, no interruption, no output files, the correct
condition order, exact original sample indices and the event check's unchanged score tolerances.
Use `--device eeg --save-calibration native.json` only if you intend to retain the fitted
parameters locally. Existing files are refused. Keep calibration packages out of version control.

On 31 December 2026 the Windows x64 Release build (ONNX Runtime 1.32.0 CPU) drained both
windows in each modality using the local seed-33 xtiny models. The final window spanned
[21,640, 23,240) at 200 Hz, anchored at 22,040. The final EEG prediction was condition 4
and the MEG prediction was condition 1. Maximum absolute differences from the corresponding
NumPy scores were 1.88e-12 and 3.73e-12, respectively. Neither observation lost samples or
dropped jobs. The deliberately short replay tests shutdown and sample alignment. It cannot
establish sustained throughput, pretrained decoding accuracy or a closed-loop latency budget.

## Continuous and paced native replay

Append `--continuous` to the native command above to check every one-second stride, or `--paced`
to feed the held-out blocks on a 200 Hz schedule. Use `--device meg` or `--device eeg` for a single
diagnostic run. The same input stream, training split and score tolerances apply. The test compares
the anchor, the first available block end, the decision and all four scores for every complete window.
The 1,600-sample context extends six seconds beyond the anchor. A decision also waits for the end of
the 73-sample input block. The paced run accounts for late input commits on the original schedule.
A block still waiting to be committed when its successor is due fails the paced check.

Use `--streaming --device eeg` or `--streaming --device meg` to keep acquisition on the same
200 Hz clock while the worker computes predictions. The producer records when it commits each
completing block and continues immediately. The worker timestamps each prediction on the same
monotonic clock. After the last block, the checker drains the worker once and compares every
prediction in order. It reports both commit-to-publication and scheduled-arrival-to-publication
latency. Neither includes display or feedback-device delay. The test rejects producer overruns,
lost samples, missing or reordered decisions and queue drops. The bounded observation retains
up to 256 predictions and this mode refuses longer fixtures before starting replay.

On 31 December 2026 on Windows (Core i7-8700K, two CPU inference threads, seed-33 xtiny),
the 163 EEG windows matched the reference during an unpaced build-load run. The maximum absolute
score error was 1.06e-11. Median, p99 and maximum commit-to-report times were 766, 2513 and 2547 ms.
The unpaced MEG process hit the 600 s timeout. A separate paced MEG run with concurrent test activity
matched all 163 decisions and block boundaries (maximum score error 1.07e-11), with commit-to-report
times of 2628, 5701 and 6663 ms. **MEG failed pacing.** Of 468 blocks, 444 were at least one block late.
The maximum producer delay reached 311.18 s. Including post-anchor context, block wait and backlog,
the worst anchor-to-report delay was 317.70 s. This serial replay drains the decoder at each decision.
It exposes accumulated delay and cannot establish performance on an independently clocked device.
On 1 January 2027, the independent `--streaming` EEG replay on this host during a Windows Release
build processed 136 of 163 predictions. It dropped 27 jobs and reported zero encoder errors.
The bounded worker queue therefore failed the lossless acquisition check. There is no complete
score or latency result for this run. Recheck on an idle host before comparing sustained throughput.

Both modalities were repeated on the idle host later that day at `c79f6ec0e9`, with the same two inference
threads and no change to the queue or the tolerances. **EEG passed:** all 163 windows were processed without a
drop and matched the reference (maximum score error 1.02e-11). Median, p99 and maximum commit-to-publication
times were 458, 498 and 501 ms, scheduled arrival to publication had a p99 of 505 ms, and none of the 468 blocks
was committed late (maximum producer delay 16.3 ms). **MEG failed:** 91 of 163 windows were processed and 72
dropped, without encoder errors. At one window per second this host needs about 1.8 s per MEG window, so the
failure is compute time and not host load.

These are diagnostic results with seeded weights. Pretrained accuracy and the G20 latency criterion remain open.
