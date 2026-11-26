from src.inference.onnx_backend import ONNXBackend
from src.inference.openvino_backend import OpenVINOBackend
from src.inference.tensorrt_backend import TensorRTBackend


class InferenceFactory:

    @staticmethod
    def create(settings):

        backends = {
            "onnx": ONNXBackend,
            "openvino": OpenVINOBackend,
            "tensorrt": TensorRTBackend
        }

        backend_class = backends.get(settings.backend)

        if backend_class is None:
            raise ValueError(
                f"Unsupported backend: {settings.backend}"
            )

        return backend_class(settings)