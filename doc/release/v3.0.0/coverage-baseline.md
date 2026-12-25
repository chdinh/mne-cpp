# MNE-CPP v3.0.0 coverage baseline

Commit: `6ce0653c6cc45dfb4b6788b380919070d1fe5b3f`
Coverage source: https://github.com/chdinh/mne-cpp/actions/runs/51707688309

## Totals

- Lines: 181,106 / 195,107 (92.82%)
- Branches: 116,840 / 171,249 (68.23%)
- Files: 1,386
- Codecov model (partials as hits): 179,416 / 195,107 (91.96%)

## Scope

| Scope | Lines | Coverage | Branches | Branch coverage |
|---|---:|---:|---:|---:|
| `src/libs` | 126,417 / 135,525 | 93.28% | 82,086 / 117,960 | 69.59% |
| `src/apps` | 36,293 / 40,024 | 90.68% | 24,169 / 38,095 | 63.44% |
| `src/tools` | 18,396 / 19,558 | 94.06% | 10,585 / 15,194 | 69.67% |

## Exclusions

| Pattern | Reported files | Reported lines | Reason |
|---|---:|---:|---|
| `*_autogen/*` | 2 | 32 | Generated in the build tree by Qt AUTOMOC/AUTOUIC/AUTORCC; not maintained source, not in the repository, and not mappable by Codecov. |
| `src/libs/mne/acq/devices/brainamp/brainamp_driver_win32.cpp` | 0 | 0 | Built only on Windows with Brain Products' BrainAmpIoCtl.h; needs the BrainAmp USB/PCI driver and an amplifier. brainamp://?simulate=1 covers the rest of the source. |
| `src/libs/mne/acq/devices/gusbamp/gusbamp_driver_win32.cpp` | 0 | 0 | The Windows SDL job measures this native binding's missing-SDK path separately. Linux tests the transfer protocol with scripted I/O; physical acquisition requires the vendor DLL and an amplifier. |
| `src/libs/mne/acq/devices/tmsi/tmsi_driver_win32.cpp` | 0 | 0 | The Windows SDL job measures this native binding's missing-SDK path separately. Linux tests the frame and mode protocol with scripted I/O; physical acquisition requires the vendor DLL and an amplifier. |
| `src/libs/mne/viz/backends/sdl/*` | 0 | 0 | Not built in the Qt-only G2 job. The Linux SDL job measures the backend and C++ browser bridge; macOS adds Metal and AppKit coverage to Codecov. |
| `src/tools/acquisition/mne_acq/acq_view_sdl.cpp` | 0 | 0 | The Qt-only G2 job builds acq_view_qt.cpp instead. The Linux SDL job runs mne_acq view on synthetic data and uploads its SDL implementation to Codecov. |

## Completeness

814 of 827 tracked translation units are in the report and 11 are excluded. 2 contain no executable code; 0 are missing; 0 reported files are untracked.
- no executable code: `src/libs/mne/inv/dipole_fit/dipole_forward.cpp`
- no executable code: `src/libs/mne/inv/minimum_norm/cmne_settings.cpp`

## Priority files

| Uncovered lines | Covered / found | File |
|---:|---:|---|
| 271 | 1,020 / 1,291 | `src/apps/mne_analyze/app/analyze_views.cpp` |
| 270 | 1,440 / 1,710 | `src/apps/mne_browse/ui/browse_commands.cpp` |
| 237 | 1,344 / 1,581 | `src/apps/mne_scan/ui/scan_window.cpp` |
| 230 | 2,870 / 3,100 | `src/libs/mne/viz/workbench/workbench_shell.cpp` |
| 216 | 2,440 / 2,656 | `src/apps/mne_scan/core/scan_session.cpp` |
| 200 | 1,744 / 1,944 | `src/apps/mne_analyze/app/analyze_window.cpp` |
| 188 | 1,459 / 1,647 | `src/libs/mne/viz/workbench/tile_workspace.cpp` |
| 186 | 1,321 / 1,507 | `src/libs/mne/viz/app/window_endpoint.cpp` |
| 178 | 1,728 / 1,906 | `src/libs/mne/viz/brain/brain_scene_view.cpp` |
| 160 | 741 / 901 | `src/apps/mne_scan/ui/scan_window_views.cpp` |
| 159 | 1,706 / 1,865 | `src/libs/mne/fwd/bem/conductor_model.cpp` |
| 135 | 1,121 / 1,256 | `src/apps/mne_browse/ui/browse_window.cpp` |
| 132 | 653 / 785 | `src/apps/mne_analyze/core/analyze_commands.cpp` |
| 131 | 1,307 / 1,438 | `src/libs/mne/fwd/source_space/source_space.cpp` |
| 127 | 1,258 / 1,385 | `src/apps/mne_analyze/core/analyze_session.cpp` |
| 123 | 1,144 / 1,267 | `src/libs/mne/engine/launcher/launcher.cpp` |
| 123 | 937 / 1,060 | `src/libs/mne/viz/app/application.cpp` |
| 122 | 749 / 871 | `src/apps/mne_scan/ui/scan_signal_views.cpp` |
| 120 | 571 / 691 | `src/libs/mne/viz/host/trace_browser_tools.cpp` |
| 114 | 992 / 1,106 | `src/apps/mne_analyze/core/analyze_file_content.cpp` |
| 111 | 651 / 762 | `src/apps/mne_analyze/app/analyze_brain_scene.cpp` |
| 109 | 1,549 / 1,658 | `src/libs/mne/io/fiff/fiff_stream.cpp` |
| 105 | 1,206 / 1,311 | `src/libs/mne/viz/panels/form_view.cpp` |
| 102 | 519 / 621 | `src/apps/mne_launcher/ui/launcher_catalog_figure.cpp` |
| 96 | 931 / 1,027 | `src/apps/mne_scan/ui/scan_modality_views.cpp` |
