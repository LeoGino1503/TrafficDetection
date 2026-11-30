from importlib import import_module


class InferenceFactory:

    @staticmethod
    def create(settings):

        backends = {
            "onnx": (".onnx_backend", "ONNXBackend"),
            "openvino": (".openvino_backend", "OpenVINOBackend"),
            "tensorrt": (".tensorrt_backend", "TensorRTBackend")
        }

        backend = backends.get(settings.backend)

        if backend is None:
            raise ValueError(
                f"Unsupported backend: {settings.backend}"
            )

        module_name, class_name = backend
        backend_class = getattr(
            import_module(module_name, __package__),
            class_name
        )

        return backend_class(settings)