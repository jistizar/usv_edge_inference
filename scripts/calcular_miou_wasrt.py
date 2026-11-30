import os
import glob
import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import json
import time

# ================= Configuración =================
VAL_IMAGES_DIR = os.path.expanduser("~/usv_edge_inference/data/lars_dataset/lars_v1.0.0_images/val/images")
VAL_MASKS_DIR = os.path.expanduser("~/usv_edge_inference/data/lars_dataset/lars_v1.0.0_annotations/val/semantic_masks")
MODEL_DIR = os.path.expanduser("~/usv_edge_inference/models") 
JSON_OUT_DIR = os.path.expanduser("~/usv_edge_inference/results/json_metrics")
INPUT_SHAPE = (512, 512)
NUM_CLASSES = 3  # 0: Agua, 1: Cielo, 2: Obstáculo
T_FRAMES = 2     # Contexto temporal para WaSR-T

os.makedirs(JSON_OUT_DIR, exist_ok=True)
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def guardar_metricas_json(nombre_motor, iou_clases, miou_calculado, latencia_ms, fps_calculado):
    partes = nombre_motor.replace(".engine", "").split("_")
    
    precision_engine = "FP32"
    if "fp16" in nombre_motor.lower(): precision_engine = "FP16"
    elif "int8" in nombre_motor.lower(): precision_engine = "INT8"

    datos_experimento = {
        "modelo_base": "WaSR-T_MobileNetV4_KD",
        "precision_tensorrt": precision_engine,
        "metricas": {
            "IoU_Obstaculo": round(float(iou_clases[0]), 4),
            "IoU_Agua": round(float(iou_clases[1]), 4),
            "IoU_Cielo": round(float(iou_clases[2]), 4),
            "mIoU_Global": round(float(miou_calculado), 4),
            "latencia_promedio_ms": round(float(latencia_ms), 2),
            "FPS": round(float(fps_calculado), 2)
        }
    }

    nombre_archivo = f"metricas_wasrt_{precision_engine.lower()}.json"
    ruta_completa = os.path.join(JSON_OUT_DIR, nombre_archivo)

    with open(ruta_completa, 'w', encoding='utf-8') as f:
        json.dump(datos_experimento, f, indent=4)

    print(f"  -> [JSON] Métricas guardadas en: {ruta_completa}")

def fast_hist(a, b, n):
    k = (a >= 0) & (a < n)
    return np.bincount(n * a[k].astype(int) + b[k], minlength=n**2).reshape(n, n)

def load_engine(engine_path):
    with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        return runtime.deserialize_cuda_engine(f.read())

def allocate_buffers(engine):
    """Adaptado para múltiples tensores de entrada/salida explícitos."""
    inputs = {}
    outputs = {}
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
    """Inferencia de doble entrada para WaSR-T."""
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

def evaluate_engine(engine_path):
    engine_name = os.path.basename(engine_path)
    print(f"\n[{'='*50}]")
    print(f"Evaluando: {engine_name}")

    engine = load_engine(engine_path)
    context = engine.create_execution_context()
    inputs, outputs, stream = allocate_buffers(engine)

    image_paths = sorted(glob.glob(os.path.join(VAL_IMAGES_DIR, "*.*")))
    hist = np.zeros((NUM_CLASSES, NUM_CLASSES))
    tiempos_inferencia = []

    # Parámetros de normalización ImageNet
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    for img_path in image_paths:
        filename = os.path.basename(img_path)
        mask_path = os.path.join(VAL_MASKS_DIR, filename.split('.')[0] + ".png")

        if not os.path.exists(mask_path): continue

        # 1. Preprocesamiento de la imagen original
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, INPUT_SHAPE, interpolation=cv2.INTER_LINEAR)
        
        # Normalización HWC a CHW
        img_float = img_resized.astype(np.float32) / 255.0
        img_chw = np.transpose(img_float, (2, 0, 1))
        img_norm = (img_chw - mean) / std

        # Preparar tensores Dual-Input (replicando imagen para simular contexto estático)
        target_data = np.ascontiguousarray(img_norm)
        context_data = np.ascontiguousarray(np.concatenate([img_norm] * T_FRAMES, axis=0))

        # 2. Ground Truth
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask_resized = cv2.resize(mask, INPUT_SHAPE, interpolation=cv2.INTER_NEAREST)

        # 3. Inferencia
        inicio = time.time()
        pred_logits = infer(context, inputs, outputs, stream, target_data, context_data)
        fin = time.time()

        if len(tiempos_inferencia) > 0 or len(image_paths) == 1:
            tiempos_inferencia.append((fin - inicio) * 1000)
        elif len(tiempos_inferencia) == 0:
            tiempos_inferencia.append((fin - inicio) * 1000)

    # 4. Posprocesamiento (Eliminar batch y hacer Argmax en canales)
        pred_logits = np.squeeze(pred_logits) # Pasa de [1, 3, 512, 512] a [3, 512, 512]
    
    pred_mask = np.argmax(pred_logits, axis=0) # Se aplasta a [512, 512]
        
    hist += fast_hist(mask_resized.flatten(), pred_mask.flatten(), NUM_CLASSES)

    # Métricas
    iou = np.diag(hist) / (hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist))
    miou = np.nanmean(iou)

    if len(tiempos_inferencia) > 1: tiempos_inferencia.pop(0)

    avg_latency_ms = np.mean(tiempos_inferencia) if tiempos_inferencia else 0
    avg_fps = 1000.0 / avg_latency_ms if avg_latency_ms > 0 else 0

    print(f"Resultados para {engine_name}:")
    print(f"  -> IoU por clase (Obstáculo, Agua, Cielo): {iou}")
    print(f"  -> mIoU Global:   {miou:.4f}")
    print(f"  -> Latencia (ms): {avg_latency_ms:.2f} | FPS: {avg_fps:.2f}")

    guardar_metricas_json(engine_name, iou, miou, avg_latency_ms, avg_fps)
    return miou

if __name__ == "__main__":
    # Filtrar solo los motores wasrt
    engine_files = glob.glob(os.path.join(MODEL_DIR, "*wasrt*.engine"))

    if not engine_files:
        print(f"No se encontraron motores WaSR-T en {MODEL_DIR}.")
        exit()

    results = {}
    for engine_file in engine_files:
        try:
            miou_score = evaluate_engine(engine_file)
            results[engine_file] = miou_score
        except Exception as e:
            print(f"Error evaluando {engine_file}: {e}")

    print("\n\n" + "="*50)
    print("RESUMEN FINAL DE mIoU (WaSR-T)")
    print("="*50)
    for model, score in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"{os.path.basename(model)}: {score:.4f}")
