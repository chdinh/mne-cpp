---
name: mne-auditory-averages
description: Check auditory and visual evoked condition labels, trial counts, channel types and timing in averaged FIFF data using the MNE-CPP gateway.
---

<!-- SPDX-License-Identifier: BSD-3-Clause
Copyright (c) 2026 MNE-CPP Authors
Christoph Dinh <christoph.dinh@mne-cpp.org> -->

# Check auditory and visual averages

Use `mne_tool_evoked_data_summary` on the requested evoked FIFF file within the operator's read roots.
For example, with the MNE-CPP test dataset's sample folder as the read root, pass the following arguments.

```json
{"meas":"sample_audvis-ave.fif"}
```

Check `isError` and `structuredContent.exit_code` before reading `structuredContent.result.sets`.
Identify conditions by `comment` and `aspect`. Preserve spelling and case. Report duplicate or missing
conditions explicitly instead of assuming left and right correspond to particular set numbers.

For each average report `nave`, the channel counts by type, `sfreq` in Hz and the interval in seconds.
The time endpoints are inclusive. Check that `(tmax - tmin) * sfreq` is within float precision of
`samples - 1`. Distinguish the duration of a sample interval from the number of samples in it.
State whether time zero is inside every interval.

When comparing conditions, flag mismatched sampling grids, channel types or aspects before interpreting
differences. Trial counts can legitimately differ after rejection. A metadata check alone cannot determine
response amplitude, peak latency, cortical location or the cause of an unequal trial count.
