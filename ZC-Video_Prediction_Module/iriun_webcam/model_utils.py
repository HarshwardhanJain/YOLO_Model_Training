import os

def detect_model_type(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".engine":
        return "engine"
    elif ext == ".onnx":
        return "onnx"
    elif ext == ".pt":
        return "pt"
    return "unknown"

def get_input_size_engine(engine_path):
    import tensorrt as trt
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
        shape = engine.get_binding_shape(0)
        return int(shape[3]), int(shape[2])

def get_input_size_onnx(onnx_path):
    import onnx
    model = onnx.load(onnx_path)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    shape = []
    for d in dims:
        val = d.dim_value if d.HasField("dim_value") else None
        shape.append(val)
    if len(shape) == 4:
        h = shape[2] if shape[2] and shape[2] > 0 else 640
        w = shape[3] if shape[3] and shape[3] > 0 else 640
        return int(w), int(h)
    return 640, 640

def get_input_size_pt(pt_path):
    try:
        from ultralytics import YOLO
        model = YOLO(pt_path)
        imgsz = None
        if hasattr(model, "model") and hasattr(model.model, "args"):
            args = model.model.args
            if "imgsz" in args and args["imgsz"]:
                imgsz = args["imgsz"]
        if imgsz is not None:
            if isinstance(imgsz, (tuple, list)) and len(imgsz) == 2:
                return int(imgsz[0]), int(imgsz[1])
            elif isinstance(imgsz, int):
                return imgsz, imgsz
    except Exception:
        pass
    return 640, 640

def get_model_input_size(path, model_type):
    if model_type == "engine":
        return get_input_size_engine(path)
    elif model_type == "onnx":
        return get_input_size_onnx(path)
    elif model_type == "pt":
        return get_input_size_pt(path)
    else:
        return 640, 640

def load_engine_if_needed(model_type, model_path, input_w, input_h):
    """
    Loads the model based on its type and returns:
      - (model, None) for onnx/pt
      - (None, (h_input, h_output, d_input, d_output, bindings, context, output_shape)) for engine
    """
    if model_type == "pt":
        from ultralytics import YOLO
        import torch
        model = YOLO(model_path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        return model, None
    elif model_type == "onnx":
        from ultralytics import YOLO
        model = YOLO(model_path)
        return model, None
    elif model_type == "engine":
        import pycuda.driver as cuda
        import pycuda.autoinit
        import tensorrt as trt
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        with open(model_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
            engine = runtime.deserialize_cuda_engine(f.read())
        context = engine.create_execution_context()
        input_binding_idx = engine.get_binding_index(engine[0])
        output_binding_idx = engine.get_binding_index(engine[1])
        input_shape = engine.get_binding_shape(input_binding_idx)
        output_shape = engine.get_binding_shape(output_binding_idx)
        input_size = trt.volume(input_shape)
        output_size = trt.volume(output_shape)
        input_dtype = trt.nptype(engine.get_binding_dtype(input_binding_idx))
        output_dtype = trt.nptype(engine.get_binding_dtype(output_binding_idx))
        h_input = cuda.pagelocked_empty(input_size, input_dtype)
        h_output = cuda.pagelocked_empty(output_size, output_dtype)
        d_input = cuda.mem_alloc(h_input.nbytes)
        d_output = cuda.mem_alloc(h_output.nbytes)
        bindings = [int(d_input), int(d_output)]
        return None, (h_input, h_output, d_input, d_output, bindings, context, output_shape)
    else:
        raise ValueError("Unsupported model type for loading: " + str(model_type))
