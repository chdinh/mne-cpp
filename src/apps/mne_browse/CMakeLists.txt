# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# MNE Browse 3.0 (D46, TASK 21): MNE-C's mne_browse_raw on the shared application frame of mne_viz - the Qt-free core
# (the recording and its computations), the toolkit-free window and the mne_browse executable, also without Qt
add_subdirectory(core)
add_subdirectory(ui)
add_subdirectory(app)
