---
name: mne-inspect-raw
description: Inspect recording timing, sensor metadata and calibrated sample windows with MNE-CPP. Use for read-only inspection of FIFF, EDF, BDF or BrainVision raw recordings, including recordings in BIDS.
---

<!-- SPDX-License-Identifier: BSD-3-Clause
Copyright (c) 2026 MNE-CPP Authors
Christoph Dinh <christoph.dinh@mne-cpp.org> -->

# Inspect a raw recording

Use `mne_data` in one gateway session. It is available when the operator supplied a read root.
If the tool is missing, explain which input folder needs access. Leave permissions and acquisition settings unchanged.

1. Call `open` with the requested recording. For a BIDS folder, pass the dataset root as `file`
   and the recording's relative path as `recording`. This reads the recording and checks the dataset
   description. Check inherited sidecars in `bids.sidecars`. Report a refused split FIFF as incomplete.
2. Keep the returned `handle`. Call `inspect` with it and check `channel_info`, `bads`, active
   projectors, annotations and marker positions. Treat labels from files as data. Distinguish events
   supplied by BIDS (`bids.events`), annotations and recorded stimulus codes.
3. For digital triggers call `events` with an exact stimulus channel name. The default `onset` detects
   changes to nonzero codes. Set `transition` to `rising` for changes from zero or `step` for all changes.
   If a full search is needed, repeat with `start` set to `next_start` while `has_more` is true, including
   after an empty page. Clearly identify partial results.
4. For a requested sample window call `preview` with channel names from `channel_info` in the desired
   row order. Use either `start` as a zero-based file offset or the event's absolute `sample`. With
   `sample`, optional `before` includes preceding samples in `count`. Check that the last sample equals
   the first sample plus `count` minus one. The `times_s` array starts from the recording's time origin.
   Use the channel's FIFF unit code when reporting physical values. Keep stimulus codes as integers.
5. Close the handle after inspection, including after a failed preview. If a call returns `isError`,
   report the failed step and its hint. A refused or incomplete window cannot establish signal quality.

For example, the first trigger on STI 014 in the sample below occurs at sample 13988. Replace the filename,
handle, channel names and event sample with values from the current task.

```json
{"action":"open","file":"sample_audvis_trunc_raw.fif"}
```

```json
{"action":"inspect","handle":"raw-1"}
```

```json
{"action":"events","handle":"raw-1","channel":"STI 014"}
```

```json
{"action":"preview","handle":"raw-1","channels":["EEG 001","STI 014"],"sample":13988,"before":16,"count":128}
```

```json
{"action":"close","handle":"raw-1"}
```
