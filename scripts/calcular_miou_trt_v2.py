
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
VAL_IMAGES_DIR = os.path.expanduser("~/usv_experiments/data/lars_dataset/lars_v1.0.0_images/val/images")
VAL_MASKS_DIR = os.path.expanduser("~/usv_experiments/data/lars_dataset/lars_v1.0.0_annotations/val/semantic_masks")
MODEL_DIR = os.path.expanduser("~/usv_experiments/models/modelos_onnx_pre_nuevos") # Ruta actualizada a la nueva carpeta
JSON_OUT_DIR = os.path.expanduser("~/usv_experiments/results/json_metrics")
INPUT_SHAPE = (512, 512)
NUM_CLASSES = 3  # 0: Agua, 1: Cielo, 2: Obstáculo

os.makedirs(JSON_OUT_DIR, exist_ok=True)

# Logger de TensorRT
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def guardar_metricas_json(nombre_motor, iou_clases, miou_calculado, latencia_ms, fps_calculado):
    """
    Estructura y guarda las métricas de evaluación de un motor TensorRT en un archivo JSON.
    """
    # Extraer metadatos del nombre del archivo (ej. deeplab_model_512x512_Bicubica_preentrenado_int8.engine)
    partes = nombre_motor.replace(".engine", "").split("_")
    
    # Manejo robusto de extracción basado en la convención de nombres
    precision_engine = "FP32" # Default
    if "fp16" in nombre_motor.lower():
        precision_engine = "FP16"
    elif "int8" in nombre_motor.lower():
        precision_engine = "INT8"
        
    metodo_interpolacion = "Desconocido"
    for p in partes:
        if p.lower() in ["bilineal", "bicubica", "lanczos4", "nearest"]:
            metodo_interpolacion = p
            break

    # 1. Estructurar el diccionario de datos
    datos_experimento = {
        "modelo_base": "DeepLabV3+_ResNet50_512x512",
        "precision_tensorrt": precision_engine,
        "metodo_interpolacion": metodo_interpolacion,
        "metricas": {
            "IoU_Agua": round(float(iou_clases[0]), 4),
            "IoU_Cielo": round(float(iou_clases[1]), 4),
            "IoU_Obstaculo": round(float(iou_clases[2]), 4),
            "mIoU_Global": round(float(miou_calculado), 4),
            "latencia_promedio_ms": round(float(latencia_ms), 2),
            "FPS": round(float(fps_calculado), 2)
        }
    }
    
    # 2. Nombrar el archivo de forma única
    nombre_archivo = f"metricas_{metodo_interpolacion}_{precision_engine}.json"
    ruta_completa = os.path.join(JSON_OUT_DIR, nombre_archivo)
    
    # 3. Volcar a JSON con indentación
    with open(ruta_completa, 'w', encoding='utf-8') as f:
        json.dump(datos_experimento, f, indent=4)
        
    print(f"  -> [JSON] Métricas guardadas en: {ruta_completa}")

def get_interpolation_flag(engine_name):
    """Determina el método de interpolación basado en el nombre del motor."""
    name_lower = engine_name.lower()
    if "bicubica" in name_lower:
        return cv2.INTER_CUBIC
    elif "bilineal" in name_lower:
        return cv2.INTER_LINEAR
    elif "lanczos4" in name_lower:
        return cv2.INTER_LANCZOS4
    elif "nearest" in name_lower:
        return cv2.INTER_NEAREST
    return cv2.INTER_LINEAR # Default

def fast_hist(a, b, n):
    """Calcula la matriz de confusión (histograma 2D) IGNORANDO el valor 255."""
    # CORRECCIÓN VITAL: Validar que los píxeles estén dentro de las clases válidas (0,1,2)
    # y excluir el índice 255 que generaba el error de "index out of bounds"
    k = (a >= 0) & (a < n)
    return np.bincount(n * a[k].astype(int) + b[k], minlength=n**2).reshape(n, n)

def load_engine(engine_path):
    """Carga el motor TensorRT serializado."""
    with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        return runtime.deserialize_cuda_engine(f.read())

def allocate_buffers(engine):
    """Reserva memoria en Host (CPU) y Device (GPU) usando la API de TensorRT 10."""
    inputs, outputs, stream = [], [], cuda.Stream()
    
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        shape = engine.get_tensor_shape(tensor_name)
        
        size = trt.volume(shape)
        dtype = trt.nptype(engine.get_tensor_dtype(tensor_name))
        
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        
        if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
            inputs.append({'name': tensor_name, 'host': host_mem, 'device': device_mem, 'shape': shape})
        else:
            outputs.append({'name': tensor_name, 'host': host_mem, 'device': device_mem, 'shape': shape})
            
    return inputs, outputs, stream

def infer(context, inputs, outputs, stream, image):
    """Ejecuta la inferencia en la GPU usando la API de TensorRT 10."""
    np.copyto(inputs[0]['host'], image.ravel())
    cuda.memcpy_htod_async(inputs[0]['device'], inputs[0]['host'], stream)
    
    for inp in inputs:
        context.set_tensor_address(inp['name'], int(inp['device']))
    for out in outputs:
        context.set_tensor_address(out['name'], int(out['device']))
    
    context.execute_async_v3(stream_handle=stream.handle)
    cuda.memcpy_dtoh_async(outputs[0]['host'], outputs[0]['device'], stream)
    stream.synchronize()
    
    output_shape = outputs[0]['shape']
    return outputs[0]['host'].reshape(output_shape)

def evaluate_engine(engine_path):
    engine_name = os.path.basename(engine_path)
    print(f"\n[{'='*50}]")
    print(f"Evaluando: {engine_name}")
    
    interp_flag = get_interpolation_flag(engine_name)
    engine = load_engine(engine_path)
    context = engine.create_execution_context()
    
    inputs, outputs, stream = allocate_buffers(engine)
    
    image_paths = sorted(glob.glob(os.path.join(VAL_IMAGES_DIR, "*.*")))
    hist = np.zeros((NUM_CLASSES, NUM_CLASSES))
    
    # Variables para medir latencia
    tiempos_inferencia = []
    
    for img_path in image_paths:
        filename = os.path.basename(img_path)
        mask_path = os.path.join(VAL_MASKS_DIR, filename.split('.')[0] + ".png")
        
        if not os.path.exists(mask_path):
            continue
            
        # Preparación de la imagen
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, INPUT_SHAPE, interpolation=interp_flag)
        img_input = img_resized.astype(np.float32)
        img_input = np.expand_dims(img_input, axis=0)
        
        # Preparación del Ground Truth
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask_resized = cv2.resize(mask, INPUT_SHAPE, interpolation=cv2.INTER_NEAREST)
        
        # Inferencia y medición de tiempo (Warump)
        inicio = time.time()
        pred = infer(context, inputs, outputs, stream, img_input)
        fin = time.time()
        
        # Ignoramos la primera inferencia (warmup) para estadísticas
        if len(tiempos_inferencia) > 0 or len(image_paths) == 1:
            tiempos_inferencia.append((fin - inicio) * 1000) # Guardar en milisegundos
        elif len(tiempos_inferencia) == 0:
            tiempos_inferencia.append((fin - inicio) * 1000)
            
        # Acumular histograma
        pred_mask = np.squeeze(pred) 
        if len(pred_mask.shape) == 3: 
            pred_mask = np.argmax(pred_mask, axis=-1)
            
        hist += fast_hist(mask_resized.flatten(), pred_mask.flatten(), NUM_CLASSES)
    
    # Calcular mIoU
    iou = np.diag(hist) / (hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist))
    miou = np.nanmean(iou)
    
    # Calcular promedios de latencia y FPS
    if len(tiempos_inferencia) > 1:
        tiempos_inferencia.pop(0) # Eliminar el warmup definitivo
        
    avg_latency_ms = np.mean(tiempos_inferencia) if tiempos_inferencia else 0
    avg_fps = 1000.0 / avg_latency_ms if avg_latency_ms > 0 else 0
    
    print(f"Resultados para {engine_name}:")
    print(f"  -> IoU por clase (Agua, Cielo, Obstáculo): {iou}")
    print(f"  -> mIoU Global:   {miou:.4f}")
    print(f"  -> Latencia (ms): {avg_latency_ms:.2f} | FPS: {avg_fps:.2f}")
    
    # VOLCAR A JSON
    guardar_metricas_json(engine_name, iou, miou, avg_latency_ms, avg_fps)
    
    return miou

if __name__ == "__main__":
    engine_files = glob.glob(os.path.join(MODEL_DIR, "*.engine"))
    
    if not engine_files:
        print(f"No se encontraron archivos .engine en el directorio {MODEL_DIR}.")
        exit()
    
    results = {}
    for engine_file in engine_files:
        try:
            miou_score = evaluate_engine(engine_file)
            results[engine_file] = miou_score
        except Exception as e:
            print(f"Error evaluando {engine_file}: {e}")
            
    print("\n\n" + "="*50)
    print("RESUMEN FINAL DE mIoU")
    print("="*50)
    for model, score in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"{os.path.basename(model)}: {score:.4f}")
