# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
#
# @since    3.0.0
# @date     December, 2026
#
"""Tests of scripts/packaging/make_macos_app_icon.py: square icons become rounded macOS icons."""

import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packaging"))
import make_macos_app_icon as icon  # noqa: E402


def square_icon(frame: int = 16, colour=(31, 101, 176), margin: int = 0) -> Image.Image:
    """A white 1024 square with a coloured frame (inset by a white margin) and a dark block in its middle."""
    image = Image.new("RGBA", (1024, 1024), (255, 255, 255, 255))
    draw = ImageDraw.Draw(image)
    if frame > 0:
        draw.rectangle((margin, margin, 1023 - margin, 1023 - margin), fill=colour + (255,))
    draw.rectangle((margin + frame, margin + frame, 1023 - margin - frame, 1023 - margin - frame), fill=(255, 255, 255, 255))
    draw.rectangle((462, 462, 561, 561), fill=(0, 0, 0, 255))
    return image


class MakeMacosAppIconTests(unittest.TestCase):
    def test_frame_is_measured(self):
        self.assertEqual(icon.frame_of(square_icon(16)), (16, 16, (31, 101, 176)))
        self.assertEqual(icon.frame_of(square_icon(20, margin=10)), (30, 20, (31, 101, 176)))
        self.assertEqual(icon.frame_of(square_icon(0))[:2], (0, 0))

    def test_corners_are_transparent_and_the_body_is_rounded(self):
        rounded = icon.rounded_icon(square_icon())
        self.assertEqual(rounded.size, (1024, 1024))
        # The corners of the canvas and of the 824 body are outside the superellipse
        for corner in [(0, 0), (1023, 0), (110, 110), (913, 110)]:
            self.assertLess(rounded.getpixel(corner)[3], 40, corner)
        # The middle of each side of the body carries the frame colour, the centre the drawing
        self.assertEqual(rounded.getpixel((512, 103))[:3], (31, 101, 176))
        self.assertEqual(rounded.getpixel((103, 512))[:3], (31, 101, 176))
        self.assertEqual(rounded.getpixel((512, 512)), (0, 0, 0, 255))
        self.assertEqual(rounded.getpixel((300, 512)), (255, 255, 255, 255))

    def test_a_frame_inset_by_a_margin_follows_the_outline(self):
        rounded = icon.rounded_icon(square_icon(20, margin=10))
        self.assertEqual(rounded.getpixel((512, 103))[:3], (31, 101, 176))
        # No second, square frame inside the rounded one
        self.assertEqual(rounded.getpixel((130, 512)), (255, 255, 255, 255))

    def test_writes_every_size_of_the_iconset(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "square.png"
            square_icon().save(source)
            icon.write(source, Path(tmp), "app")
            iconset = Path(tmp) / "app.iconset"
            for size in icon.SIZES:
                self.assertEqual(Image.open(iconset / f"icon_{size}x{size}.png").size, (size, size))
                self.assertEqual(Image.open(iconset / f"icon_{size}x{size}@2x.png").size, (2 * size, 2 * size))

    def test_refuses_a_non_square_icon(self):
        with self.assertRaises(ValueError):
            icon.rounded_icon(Image.new("RGBA", (100, 80)))


if __name__ == "__main__":
    unittest.main()
