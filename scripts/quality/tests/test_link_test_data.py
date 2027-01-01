#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Unit tests of scripts/data/link_test_data.py."""

import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("link_test_data", ROOT / "scripts/data/link_test_data.py")
link_test_data = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(link_test_data)


class LinkTestData(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        self.clone = root / "clone"
        probe = self.clone / link_test_data.PROBE
        probe.parent.mkdir(parents=True)
        probe.write_bytes(b"data")
        self.path = root / "repo" / link_test_data.SUBMODULE
        self.path.mkdir(parents=True)
        for name, value in (("REPO", root / "repo"), ("git", lambda *args, **kwargs: "S "), ("recorded_commit", lambda: "")):
            patch = mock.patch.object(link_test_data, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def link(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = link_test_data.link(self.clone)
        return code, err.getvalue()

    def unlink(self):
        if link_test_data.is_link(self.path):
            self.path.unlink()

    def test_links_and_links_again(self):
        self.addCleanup(self.unlink)
        for _ in range(2):
            self.assertEqual(self.link(), (0, ""))
            self.assertTrue(link_test_data.is_link(self.path))
            self.assertEqual((self.path / link_test_data.PROBE).read_bytes(), b"data")
        self.unlink()
        self.assertTrue((self.clone / link_test_data.PROBE).is_file(), "removing the link must keep the data")

    @unittest.skipUnless(os.name == "nt", "junctions exist on Windows only")
    def test_links_without_the_privilege_for_symbolic_links(self):
        self.addCleanup(self.unlink)
        with mock.patch.object(link_test_data.os, "symlink", side_effect=OSError(1314, "privilege")):
            self.assertEqual(self.link(), (0, ""))
        self.assertTrue(os.path.isjunction(self.path))

    def test_a_failure_leaves_the_folder(self):
        with mock.patch.object(link_test_data, "make_link", side_effect=OSError("denied")):
            code, message = self.link()
        self.assertEqual(code, 1)
        self.assertIn("denied", message)
        self.assertTrue(self.path.is_dir() and not any(self.path.iterdir()))

    def test_a_populated_folder_is_kept(self):
        (self.path / "own").write_text("x")
        self.assertEqual(self.link()[0], 1)
        self.assertEqual((self.path / "own").read_text(), "x")


if __name__ == "__main__":
    unittest.main()
