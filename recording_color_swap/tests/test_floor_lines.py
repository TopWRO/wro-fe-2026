#!/usr/bin/env python3
"""Offline checks for floor-line exclusion and floor_line_tool.py (no camera, no motors)."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

NEW = Path(__file__).resolve().parents[1]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


processor = load_file("pillar_color_processor", NEW / "pillar_color_processor.py")
# Keep tests independent of a venue floor_lines.json present on the car.
processor.FLOOR_LINES_PATH = NEW / "tests" / "no_floor_lines_for_tests.json"
tool = load_file("_floor_line_tool_for_tests", NEW / "floor_line_tool.py")

ORANGE = (230, 105, 30)   # hue ~11: inside the red seed range, like venue tape
RED = (180, 10, 15)
ORANGE_LINES = [("orange", (8, 54, 70), (16, 255, 255), 0.5)]


def tape_scene(with_pillar=True):
    """White mat, a long diagonal orange tape and optionally a compact red pillar."""
    rgb = np.full((240, 320, 3), 220, np.uint8)
    cv2.line(rgb, (10, 230), (200, 120), ORANGE, 9)
    if with_pillar:
        rgb[40:150, 240:275] = RED
    return rgb


def tape_pixels():
    mask = np.zeros((240, 320), np.uint8)
    cv2.line(mask, (10, 230), (200, 120), 255, 9)
    return mask != 0


def red_targets(detections):
    return [(d["metrics"]["bbox_xywh"], d["metrics"]["decision"])
            for d in detections if d["metrics"]["source_color"] == "red"]


class FloorLineFile(unittest.TestCase):
    def write(self, folder, data):
        path = Path(folder) / "floor_lines.json"
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return path

    def test_missing_disabled_or_broken_file_turns_exclusion_off(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(processor.load_floor_lines(Path(folder) / "none.json"), [])
            off = {"enabled": False, "lines": {"orange": {"hsv_min": [8, 54, 70], "hsv_max": [16, 255, 255]}}}
            self.assertEqual(processor.load_floor_lines(self.write(folder, off)), [])
            self.assertEqual(processor.load_floor_lines(self.write(folder, "{not json")), [])
            bad = {"enabled": True, "lines": {"orange": {"hsv_min": [20, 0, 0], "hsv_max": [10, 255, 255]}}}
            self.assertEqual(processor.load_floor_lines(self.write(folder, bad)), [])

    def test_valid_file_is_loaded_by_the_processor(self):
        data = {"enabled": True, "min_line_share": 0.6,
                "lines": {"orange": {"hsv_min": [8, 54, 70], "hsv_max": [16, 255, 255]}}}
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = self.write(folder, data)
            self.assertEqual(processor.load_floor_lines(path),
                             [("orange", (8, 54, 70), (16, 255, 255), 0.6)])
            runner = processor.PillarColorProcessor(floor_lines_path=path)
            self.assertEqual(len(runner.floor_lines), 1)


class FloorLineExclusion(unittest.TestCase):
    def test_orange_tape_is_removed_and_red_pillar_is_unchanged(self):
        rgb = tape_scene()
        tape = tape_pixels()
        _, _, before = processor.process_frame(rgb)
        red_before = processor.process_frame.last_color_masks["red"] != 0
        self.assertGreater(np.count_nonzero(red_before & tape), 0.5 * tape.sum(),
                           "test scene must reproduce the tape-as-red problem")
        _, _, after = processor.process_frame(rgb, floor_lines=ORANGE_LINES)
        red_after = processor.process_frame.last_color_masks["red"] != 0
        self.assertEqual(np.count_nonzero(red_after & tape), 0)
        pillar = [t for t in red_targets(before) if t[0][0] >= 200]
        self.assertEqual(pillar, red_targets(after))

    def test_no_floor_lines_is_identical_to_previous_behavior(self):
        rgb = tape_scene()
        out0, changed0, ds0 = processor.process_frame(rgb)
        out1, changed1, ds1 = processor.process_frame(rgb, floor_lines=[])
        np.testing.assert_array_equal(out0, out1)
        np.testing.assert_array_equal(changed0, changed1)
        self.assertEqual(red_targets(ds0), red_targets(ds1))


class FloorLineTool(unittest.TestCase):
    def test_finder_keeps_tape_but_not_pillar_or_wall_band(self):
        rgb = tape_scene()
        rgb[:30] = 40                              # dark wall area
        rgb[22:30, 20:300] = (150, 70, 20)         # long orange-brown strip on the wall
        keep, _ = tool.find_line_pixels(rgb, "orange")
        tape = tape_pixels()
        self.assertGreater(np.count_nonzero(keep & tape), 0.6 * tape.sum())
        self.assertFalse(keep[40:150, 240:275].any())
        self.assertFalse(keep[:31].any())

    def test_calibrate_writes_file_and_enable_disable(self):
        with tempfile.TemporaryDirectory() as folder:
            photos = Path(folder) / "photos"
            (photos / "orange").mkdir(parents=True)
            for i in range(3):
                bgr = cv2.cvtColor(tape_scene(with_pillar=False), cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(photos / "orange" / "dual_{}_raw.png".format(i)), bgr)
            (photos / "orange" / "empty_raw.png").write_bytes(b"")
            lines_file = Path(folder) / "floor_lines.json"
            with patch.object(tool, "LINES_FILE", lines_file), patch.object(tool, "CHECK_SETS", []), \
                    contextlib.redirect_stdout(io.StringIO()):
                tool.calibrate(SimpleNamespace(photos=str(photos), no_check=True))
                data = json.loads(lines_file.read_text(encoding="utf-8"))
                self.assertTrue(data["enabled"])
                low, high = data["lines"]["orange"]["hsv_min"], data["lines"]["orange"]["hsv_max"]
                self.assertLessEqual(low[0], 11)
                self.assertGreaterEqual(high[0], 11)
                self.assertTrue((photos / "calibration_sheet.png").exists())
                tool.set_enabled(False)
                self.assertEqual(processor.load_floor_lines(lines_file), [])
                tool.set_enabled(True)
                self.assertEqual(len(processor.load_floor_lines(lines_file, quiet=True)), 1)

    def test_both_lines_in_one_photo(self):
        rgb = tape_scene(with_pillar=False)
        cv2.line(rgb, (10, 200), (200, 90), (30, 50, 160), 9)    # blue tape right next to the orange one
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        with tempfile.TemporaryDirectory() as folder:
            photos = Path(folder) / "photos"
            for sub in ("orange", "lines"):
                (photos / sub).mkdir(parents=True)
            cv2.imwrite(str(photos / "orange" / "a_raw.png"), bgr)
            lines_file = Path(folder) / "floor_lines.json"
            with patch.object(tool, "LINES_FILE", lines_file), patch.object(tool, "CHECK_SETS", []), \
                    contextlib.redirect_stdout(io.StringIO()):
                tool.calibrate(SimpleNamespace(photos=str(photos), no_check=True))
                only_orange = json.loads(lines_file.read_text(encoding="utf-8"))["lines"]
                self.assertEqual(set(only_orange), {"orange"})
                self.assertLessEqual(only_orange["orange"]["hsv_max"][0], 30)
                (photos / "orange" / "a_raw.png").rename(photos / "lines" / "a_raw.png")
                tool.calibrate(SimpleNamespace(photos=str(photos), no_check=True))
                both = json.loads(lines_file.read_text(encoding="utf-8"))["lines"]
                self.assertEqual(set(both), {"orange", "blue"})
                self.assertGreaterEqual(both["blue"]["hsv_min"][0], 90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
