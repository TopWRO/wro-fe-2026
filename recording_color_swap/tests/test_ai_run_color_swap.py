"""AI image-path tests; cameras, models and actuators are strictly fake.

Run at the project root with:
    python -B -m unittest discover -s recording_color_swap/tests -v
No physical SDK is imported or hardware constructed by this module.
"""
import builtins
import contextlib
import importlib
import importlib.util
import inspect
import io
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[2]


def forbidden_hardware(*args, **kwargs):
    raise AssertionError("Physical hardware/model construction is forbidden in these tests")


def load_core():
    names = ("sense_hat", "serial", "dynamixel_sdk", "donkeycar",
             "donkeycar.parts", "donkeycar.parts.keras", "donkeycar.parts.camera")
    modules = {name: ModuleType(name) for name in names}
    modules["sense_hat"].SenseHat = forbidden_hardware
    modules["serial"].Serial = forbidden_hardware
    modules["dynamixel_sdk"].__all__ = []
    modules["donkeycar.parts.keras"].KerasInterpreter = forbidden_hardware
    modules["donkeycar.parts.keras"].KerasLinear = forbidden_hardware
    modules["donkeycar.parts.camera"].PiCamera = forbidden_hardware
    spec = importlib.util.spec_from_file_location("_ai_swap_core_test", PROJECT / "AFI_CUP_V05.py")
    core = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        sys.modules[spec.name] = core
        spec.loader.exec_module(core)
    return core


def frames(count=3):
    result = []
    for i in range(count):
        rgb = np.full((240, 320, 3), 220, np.uint8)
        rgb[40:190, 35+i:70+i] = (180, 10, 15)
        rgb[60:180, 190+i:230+i] = (12, 100, 30)
        result.append(rgb)
    return result


class AIRunColorSwapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.core = load_core()

    def car(self, images, stop=1080):
        # Deliberately bypass CarController.__init__: no real devices exist.
        car = self.core.CarController.__new__(self.core.CarController)
        car.camera = SimpleNamespace(run=Mock(side_effect=images))
        received = []

        def infer(rgb):
            received.append(rgb.copy())
            return .2, .8

        car.ai_pilot = SimpleNamespace(run=Mock(side_effect=infer))
        car.steering = SimpleNamespace(run=Mock())
        car.throttle = SimpleNamespace(run=Mock())
        car.read_sensors = Mock(side_effect=[{"angle": 0.0}]*(len(images)-1) + [{"angle": stop}])
        return car, received

    @contextlib.contextmanager
    def quiet_clock(self):
        with patch.object(self.core.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
            yield

    @contextlib.contextmanager
    def factory(self, constructor):
        module = ModuleType("recording_color_swap.pillar_color_processor")
        module.PillarColorProcessor = constructor
        with patch.dict(sys.modules, {module.__name__: module}):
            yield

    def test_defaults_preserve_previous_positional_parameters(self):
        sig = inspect.signature(self.core.CarController.ai_run)
        self.assertEqual(list(sig.parameters), ["self", "stop_delta_deg", "max_speed", "loop_hz", "color_swap"])
        self.assertIs(sig.parameters["color_swap"].default, False)
        self.assertEqual(sig.parameters["stop_delta_deg"].default, 1080.0)
        self.assertEqual(sig.parameters["max_speed"].default, self.core.AI_MAX_SPEED_DEFAULT)
        self.assertEqual(sig.parameters["loop_hz"].default, self.core.AI_LOOP_HZ)

    def test_disabled_never_imports_processor_and_preserves_raw_resize(self):
        original_import = builtins.__import__

        def guarded(name, *args, **kwargs):
            if "recording_color_swap" in name:
                raise AssertionError("Disabled call imported the color processor")
            return original_import(name, *args, **kwargs)

        for explicit in (False, True):
            with self.subTest(explicit_false=explicit):
                images = frames()
                car, received = self.car(images)
                with patch.object(builtins, "__import__", side_effect=guarded), self.quiet_clock():
                    if explicit:
                        car.ai_run(color_swap=False)
                    else:
                        car.ai_run()
                for actual, original in zip(received, images):
                    np.testing.assert_array_equal(actual, cv2.resize(original, (160, 120)))

    def test_enabled_reuses_one_processor_and_converts_before_resize(self):
        images = frames()
        originals = [image.copy() for image in images]
        seen = []

        def convert(rgb):
            self.assertEqual(rgb.shape, (240, 320, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            seen.append(rgb)
            return rgb[:, :, [1, 0, 2]].copy()

        processor = SimpleNamespace(run=Mock(side_effect=convert))
        constructor = Mock(return_value=processor)
        car, received = self.car(images)
        with self.factory(constructor), self.quiet_clock():
            car.ai_run(color_swap=True)
        constructor.assert_called_once_with()
        self.assertEqual(processor.run.call_count, len(images))
        for index, actual in enumerate(received):
            self.assertIs(seen[index], images[index])
            np.testing.assert_array_equal(images[index], originals[index])
            expected = cv2.resize(images[index][:, :, [1, 0, 2]], (160, 120))
            np.testing.assert_array_equal(actual, expected)

    def test_each_ai_run_call_starts_a_fresh_processor(self):
        processors = []

        def create():
            instance = SimpleNamespace(run=Mock(side_effect=lambda rgb: rgb.copy()))
            processors.append(instance)
            return instance

        constructor = Mock(side_effect=create)
        with self.factory(constructor), self.quiet_clock():
            for _ in range(2):
                car, _ = self.car(frames(2))
                car.ai_run(color_swap=True)
        self.assertEqual(constructor.call_count, 2)
        self.assertIsNot(processors[0], processors[1])
        self.assertEqual([p.run.call_count for p in processors], [2, 2])

    def test_real_recording_processor_produces_identical_ai_inputs(self):
        # Only the pure NumPy/OpenCV processor is real, never its preview/main.
        with patch.object(sys, "path", [str(PROJECT), *sys.path]):
            module = importlib.import_module("recording_color_swap.pillar_color_processor")
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                images = frames(6)
                processor = module.PillarColorProcessor()
                expected = [cv2.resize(processor.run(rgb) if enabled else rgb, (160, 120)) for rgb in images]
                if enabled:
                    self.assertTrue(any(not np.array_equal(image, cv2.resize(raw, (160, 120)))
                                        for image, raw in zip(expected, images)))
                car, received = self.car(images)
                with patch.dict(sys.modules, {"recording_color_swap.pillar_color_processor": module}), self.quiet_clock():
                    car.ai_run(color_swap=enabled)
                for actual, expected_image in zip(received, expected):
                    np.testing.assert_array_equal(actual, expected_image)

    def test_steering_throttle_limit_and_positive_negative_stops_are_unchanged(self):
        constructor = Mock(side_effect=lambda: SimpleNamespace(run=lambda rgb: rgb.copy()))
        for enabled in (False, True):
            for stop in (1080, -1080):
                with self.subTest(enabled=enabled, stop=stop):
                    car, _ = self.car(frames(3), stop=stop)
                    with self.factory(constructor), self.quiet_clock():
                        car.ai_run(stop, .4, 20, color_swap=enabled)
                    self.assertEqual(car.camera.run.call_count, 3)
                    self.assertEqual(car.read_sensors.call_count, 3)
                    for call in car.steering.run.call_args_list:
                        self.assertAlmostEqual(call.args[0], .2*self.core.AI_RUN_ANGLE_OFFSET)
                    self.assertEqual(car.throttle.run.call_count, 4)
                    for call in car.throttle.run.call_args_list[:-1]:
                        self.assertAlmostEqual(call.args[0], .8*.4)
                    car.throttle.run.assert_called_with(0)

    def test_non_boolean_option_fails_before_any_processing_or_control(self):
        for value in ("True", "False", 0, 1, None):
            with self.subTest(value=value):
                car, _ = self.car(frames(1))
                with self.assertRaises(TypeError):
                    car.ai_run(color_swap=value)
                car.camera.run.assert_not_called()
                car.ai_pilot.run.assert_not_called()
                car.throttle.run.assert_not_called()

    def test_initialization_failure_never_falls_back_to_unprocessed_driving(self):
        constructor = Mock(side_effect=ValueError("invalid color model"))
        car, _ = self.car(frames(1))
        with self.factory(constructor), self.assertRaisesRegex(ValueError, "invalid color model"):
            car.ai_run(color_swap=True)
        car.camera.run.assert_not_called()
        car.ai_pilot.run.assert_not_called()
        car.throttle.run.assert_not_called()

    def test_frame_failure_is_propagated_before_prediction_or_motor_update(self):
        constructor = Mock(return_value=SimpleNamespace(run=Mock(side_effect=ValueError("bad RGB frame"))))
        car, _ = self.car(frames(1))
        with self.factory(constructor), self.quiet_clock(), self.assertRaisesRegex(ValueError, "bad RGB frame"):
            car.ai_run(color_swap=True)
        car.ai_pilot.run.assert_not_called()
        car.steering.run.assert_not_called()
        car.throttle.run.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
