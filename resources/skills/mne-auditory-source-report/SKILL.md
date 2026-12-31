---
name: mne-auditory-source-report
description: Average left-ear tones from the original MNE sample recording, compute a cortical dSPM estimate in MNE Analyze and save an HTML report of the peak vertex and time course.
---

<!-- SPDX-License-Identifier: BSD-3-Clause
Copyright (c) 2026 MNE-CPP Authors
Christoph Dinh <christoph.dinh@mne-cpp.org> -->

# From raw MEG to a source report

Use this procedure for the MNE sample dataset. Event 1 means left-ear tones in this recording.
For other recordings, confirm the event codes, anatomy and inverse operator separately.

Use `mne_app_analyze` in a fresh session with permission to act. If permission is denied, stop and
explain the grant needed. Keep the same instance throughout. Confirm the user wants both output
files and has chosen the output folder. Substitute absolute paths for `<sample>` (the
`MNE-sample-data` directory) and `<out>` (an existing, writable output directory) in these calls.
Keep any existing files intact. After each call check `isError` and inspect `structuredContent.result`.
Stop at the first failure and explain how to recover.

## Open the anatomy and raw recording

```json
{"command":"analyze.subject.open","params":{"subjects_dir":"<sample>/subjects","subject":"sample"},"detail":"full"}
```

Check the subject name and that `parcellation` is true.

```json
{"command":"analyze.file.open","params":{"file":"<sample>/MEG/sample/sample_audvis_raw.fif"},"detail":"full"}
```

Check `kind` is `raw`. Use the original recording throughout.

## Average accepted epochs

The defaults apply the projectors, reject artefacts and subtract the mean from the start of the epoch
through time zero. MEG channels contribute to the average and EOG contributes to rejection.

```json
{"command":"analyze.evoked.average","params":{"measurement":"<sample>/MEG/sample/sample_audvis_raw.fif","events":[1],"channels":"meg","comment":"Left Auditory","tmin":-0.2,"tmax":0.5,"baseline":true,"file":"<out>/left-auditory-ave.fif"},"detail":"full"}
```

If the call returns an MCP task, poll `tasks/get` with its `taskId` until it completes. Check the returned
tool result for errors and use its final average directly. Otherwise substitute the returned job ID for
`<job>` and wait for that job to finish before proceeding.

```json
{"command":"app.job","params":{"job":"<job>","wait_s":120},"detail":"full"}
```

If still running, wait on the same job. Once `state` is `done`, take the nested result.
In either case check the output path, trial count `nave`, rejected count `dropped` and accepted `epoch_samples` in the
original recording. Keep these sample indices separate from the sample number in the average.

## Estimate the cortical response and save the report

```json
{"command":"analyze.file.open","params":{"file":"<sample>/MEG/sample/sample_audvis-meg-oct-6-meg-inv.fif"},"detail":"full"}
```

Check `kind` is `inverse`. Apply it to the just-computed average.

```json
{"command":"analyze.results.apply_inverse","params":{"method":"dSPM","snr":3,"condition":0},"detail":"full"}
```

Inspect the post-stimulus peak and check its hemisphere, vertex, anatomical label and MRI placement.

```json
{"command":"analyze.results.report","params":{"file":"<out>/left-auditory-dspm.html"},"detail":"full"}
```

Check the report names the sample subject and Left Auditory condition, and its peak matches the estimate.
Return both file paths and the trial counts. Report the dimensionless dSPM value, latency in milliseconds
(`peak.time` is in seconds), hemisphere, vertex, label and MRI surface RAS `position_mm`.
A disagreement with the expected superior temporal response around 100 ms warrants investigation.
