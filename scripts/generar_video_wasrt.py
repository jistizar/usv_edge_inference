import os
import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import time

# ================= Configuración =================
ENGINE_PATH = os.path.expanduser("~/usv_edge_inference/models/kd_wasrt_mnv4_int8.engine")
VIDEO_IN = os.path.expanduser("~/usv_edge_inference/data/video_test_river.mp4")
VIDEO_OUT = os.path.expanduser("~/usv_edge_inference/results/video_segmentado_kd_int8.mp4")
INPUT_SHAPE = (512, 512)
T_FRAMES = 2

# Colores BGR para OpenCV: 0=Obstáculo (Rojo), 1=Agua (Azul), 2=Cielo (Celeste)
COLOR_MAP = np.array([
    [0, 0, 255],    # 0: Obstáculo (Rojo)
    [255, 0, 0],    # 1: Agua (Azul)
    [255, 255, 0]   # 2: Cielo (Celeste)
], dtype=np.uint8)

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def load_engine(engine_path):
    with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        return runtime.deserialize_cuda_engine(f.read())

def allocate_buffers(engine):
    inputs, outputs = {}, {}
    stream = cuda.Stream()
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        shape = engine.get_tensor_shape(tensor_name)
        size = trt.volume(shape)
        dtype = trt.nptype(engine.get_tensor_dtype(tensor_name))
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
            inputs[tensor_name] = {'host': host_mem, 'device': device_mem, 'shape': shape}
        else:
            outputs[tensor_name] = {'host': host_mem, 'device': device_mem, 'shape': shape}
    return inputs, outputs, stream

def infer(context, inputs, outputs, stream, target_data, context_data):
    np.copyto(inputs['input_target']['host'], target_data.ravel())
    np.copyto(inputs['input_context']['host'], context_data.ravel())
    cuda.memcpy_htod_async(inputs['input_target']['device'], inputs['input_target']['host'], stream)
    cuda.memcpy_htod_async(inputs['input_context']['device'], inputs['input_context']['host'], stream)
    
    context.set_tensor_address('input_target', int(inputs['input_target']['device']))
    context.set_tensor_address('input_context', int(inputs['input_context']['device']))
    context.set_tensor_address('output_logits', int(outputs['output_logits']['device']))
    
    context.execute_async_v3(stream_handle=stream.handle)
    cuda.memcpy_dtoh_async(outputs['output_logits']['host'], outputs['output_logits']['device'], stream)
    stream.synchronize()
    return outputs['output_logits']['host'].reshape(outputs['output_logits']['shape'])

def procesar_video():
    print(f"Cargando motor: {os.path.basename(ENGINE_PATH)}")
    engine = load_engine(ENGINE_PATH)
    context = engine.create_execution_context()
    inputs, outputs, stream = allocate_buffers(engine)

    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        print("Error al abrir el video fuente.")
        return

    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    cuatrocc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(VIDEO_OUT, cuatrocc, fps, (orig_width, orig_height))

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    frame_idx = 0
    print("Iniciando procesamiento de video...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # Preprocesamiento
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, INPUT_SHAPE, interpolation=cv2.INTER_LINEAR)
        img_float = img_resized.astype(np.float32) / 255.0
        img_chw = np.transpose(img_float, (2, 0, 1))
        img_norm = (img_chw - mean) / std

        target_data = np.ascontiguousarray(img_norm)
        context_data = np.ascontiguousarray(np.concatenate([img_norm] * T_FRAMES, axis=0))

        # Inferencia
        pred_logits = infer(context, inputs, outputs, stream, target_data, context_data)
        
        # Posprocesamiento (eliminando batch dimension)
        pred_logits = np.squeeze(pred_logits)
        pred_mask = np.argmax(pred_logits, axis=0) # Shape [512, 512]

        # Colorear la máscara
        color_mask = COLOR_MAP[pred_mask]
        
        # Redimensionar la máscara coloreada al tamaño original del video
        color_mask_resized = cv2.resize(color_mask, (orig_width, orig_height), interpolation=cv2.INTER_NEAREST)

        # Superponer con transparencia (Alpha = 0.5)
        overlay = cv2.addWeighted(frame, 0.5, color_mask_resized, 0.5, 0)
        out.write(overlay)

        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"Procesados {frame_idx} frames...")

    cap.release()
    out.release()
    print(f"\n¡Video guardado con éxito en: {VIDEO_OUT}!")

if __name__ == "__main__":
    procesar_video()
