from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.inference import inference_factory


class InferenceFactoryTests(unittest.TestCase):

    def test_factory_imports_only_selected_backend(self):
        calls = []

        class FakeBackend:
            def __init__(self, settings):
                self.settings = settings

        def fake_import_module(module_name, package):
            calls.append((module_name, package))
            return SimpleNamespace(ONNXBackend=FakeBackend)

        settings = SimpleNamespace(backend="onnx")
        with patch.object(
            inference_factory,
            "import_module",
            side_effect=fake_import_module
        ):
            backend = inference_factory.InferenceFactory.create(settings)

        self.assertIsInstance(backend, FakeBackend)
        self.assertIs(backend.settings, settings)
        self.assertEqual(calls, [(".onnx_backend", "src.inference")])

    def test_factory_rejects_unsupported_backend(self):
        with self.assertRaisesRegex(
            ValueError,
            "Unsupported backend: invalid"
        ):
            inference_factory.InferenceFactory.create(
                SimpleNamespace(backend="invalid")
            )

