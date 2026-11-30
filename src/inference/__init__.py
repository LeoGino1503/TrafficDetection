from importlib import import_module

_EXPORTS = {
    "BaseInference": (".base", "BaseInference"),
    "ONNXBackend": (".onnx_backend", "ONNXBackend"),
    "OpenVINOBackend": (".openvino_backend", "OpenVINOBackend"),
    "TensorRTBackend": (".tensorrt_backend", "TensorRTBackend"),
    "InferenceFactory": (".inference_factory", "InferenceFactory"),
    "Preprocessor": (".preprocessor", "Preprocessor"),
    "Postprocessor": (".postprocessor", "Postprocessor"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attribute_name = _EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value