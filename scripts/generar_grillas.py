import os
import glob
import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ================= Configuración =================
VAL_IMAGES_DIR = os.path.expanduser("~/usv_experiments/data/lars_dataset/lars_v1.0.0_images/val/images")
VAL_MASKS_DIR = os.path.expanduser("~/usv_experiments/data/lars_dataset/lars_v1.0.0_annotations/val/semantic_masks")
MODEL_DIR = os.path.expanduser("~/usv_experiments/models/modelos_onnx_pre_nuevos")
INPUT_SHAPE = (512, 512)

# Paleta de colores para visualización (RGB)
# 0: Agua (Azul), 1: Cielo (Gris/Celeste), 2: Obstáculo (Rojo)
COLOR_PALETTE = np.array([
    [0, 0, 255],      # Agua
    [135, 206, 235],  # Cielo
    [255, 0, 0]       # Obstáculo
], dtype=np.uint8)

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def get_interpolation_flag(engine_name):
    name_lower = engine_name.lower()
    if "bicubica" in name_lower: return cv2.INTER_CUBIC
    elif "bilineal" in name_lower: return cv2.INTER_LINEAR
    elif "lanczos4" in name_lower: return cv2.INTER_LANCZOS4
    elif "nearest" in name_lower: return cv2.INTER_NEAREST
    return cv2.INTER_LINEAR

def load_engine(engine_path):
    with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        return runtime.deserialize_cuda_engine(f.read())

def allocate_buffers(engine):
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
    np.copyto(inputs[0]['host'], image.ravel())
    cuda.memcpy_htod_async(inputs[0]['device'], inputs[0]['host'], stream)
    
    for inp in inputs:
        context.set_tensor_address(inp['name'], int(inp['device']))
    for out in outputs:
        context.set_tensor_address(out['name'], int(out['device']))
        
    context.execute_async_v3(stream_handle=stream.handle)
    cuda.memcpy_dtoh_async(outputs[0]['host'], outputs[0]['device'], stream)
    stream.synchronize()
    
    return outputs[0]['host'].reshape(outputs[0]['shape'])

def decode_segmentation(mask, palette):
    """Convierte una máscara 2D con IDs de clase a una imagen RGB, manejando ignores (255)."""
    # Copiamos la máscara para no alterar la original
    m = mask.copy()
    
    # Mapear cualquier valor fuera del rango de clases (ej. 255 de ignore index) al color negro (fondo/ignorado)
    m[m >= len(palette)] = 0 
    
    colored_mask = palette[m.astype(int)]
    return colored_mask

def process_engine_visuals(engine_path, image_paths):
    model_name = os.path.basename(engine_path)
    print(f"Generando visualizaciones para: {model_name}")
    
    interp_flag = get_interpolation_flag(model_name)
    engine = load_engine(engine_path)
    context = engine.create_execution_context()
    inputs, outputs, stream = allocate_buffers(engine)
    
    pdf_filename = f"grillas_{model_name.replace('.engine', '.pdf')}"
    
    with PdfPages(pdf_filename) as pdf:
        for img_path in image_paths:
            filename = os.path.basename(img_path)
            mask_path = os.path.join(VAL_MASKS_DIR, filename.split('.')[0] + ".png")
            
            if not os.path.exists(mask_path): continue
                
            # 1. Preparar imagen original
            img_bgr = cv2.imread(img_path)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, INPUT_SHAPE, interpolation=interp_flag)
            
            # Input de red neuronal
            img_input = np.expand_dims(img_resized.astype(np.float32), axis=0)
            
            # 2. Preparar Ground Truth
            gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            gt_resized = cv2.resize(gt_mask, INPUT_SHAPE, interpolation=cv2.INTER_NEAREST)
            gt_colored = decode_segmentation(gt_resized, COLOR_PALETTE)
            
            # 3. Predicción
            pred = infer(context, inputs, outputs, stream, img_input)
            pred_mask = np.squeeze(pred)
            if len(pred_mask.shape) == 3:
                pred_mask = np.argmax(pred_mask, axis=-1)
            pred_colored = decode_segmentation(pred_mask, COLOR_PALETTE)
            
            # 4. Generar Grilla (Matplotlib)
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            fig.suptitle(f"Imagen: {filename}", fontsize=14)
            
            axes[0].imshow(img_resized)
            axes[0].set_title("Imagen Original")
            axes[0].axis('off')
            
            axes[1].imshow(gt_colored)
            axes[1].set_title("Ground Truth")
            axes[1].axis('off')
            
            axes[2].imshow(pred_colored)
            axes[2].set_title("Predicción TensorRT")
            axes[2].axis('off')
            
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
            
    print(f" -> Guardado: {pdf_filename}")

if __name__ == "__main__":
    # Obtener exactamente 10 imágenes válidas
    all_images = sorted(glob.glob(os.path.join(VAL_IMAGES_DIR, "*.*")))
    selected_images = []
    
    for img in all_images:
        mask = os.path.join(VAL_MASKS_DIR, os.path.basename(img).split('.')[0] + ".png")
        if os.path.exists(mask):
            selected_images.append(img)
        if len(selected_images) == 10:
            break
            
    engine_files = glob.glob(os.path.join(MODEL_DIR, "*.engine"))
    
    for engine_file in engine_files:
        try:
            process_engine_visuals(engine_file, selected_images)
        except Exception as e:
            print(f"Error procesando {engine_file}: {e}")
