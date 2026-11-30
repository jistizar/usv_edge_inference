import os
import glob
import numpy as np
import cv2
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

# ==========================================================
# Configuración de Rutas y Parámetros
# ==========================================================
ONNX_DIR = os.path.expanduser("~/usv_edge_inference/models")
CALIB_IMAGES_DIR = os.path.expanduser("~/usv_edge_inference/data/lars_dataset/lars_v1.0.0_images/train/images")
INPUT_SHAPE = (512, 512) 
BATCH_SIZE = 1
MAX_CALIBRATION_IMAGES = 400
T_FRAMES = 2 # Tamaño del contexto temporal de WaSR-T

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

# ==========================================================
# Clase del Calibrador Dual-Input para WaSR-T
# ==========================================================
class DualInputCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, training_data_dir, cache_file, batch_size, input_shape, interp_flag):
        super().__init__()
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.input_shape = input_shape
        self.interp_flag = interp_flag
        
        all_imgs = sorted(glob.glob(os.path.join(training_data_dir, "*.*")))
        self.image_paths = all_imgs[:MAX_CALIBRATION_IMAGES]
        self.current_index = 0
        
        target_bytes = self.batch_size * 3 * input_shape[0] * input_shape[1] * 4
        context_bytes = self.batch_size * (T_FRAMES * 3) * input_shape[0] * input_shape[1] * 4
        
        self.device_target = cuda.mem_alloc(int(target_bytes))
        self.device_context = cuda.mem_alloc(int(context_bytes))

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.current_index + self.batch_size > len(self.image_paths):
            return None
            
        print(f"\rProcesando imagen {self.current_index + 1} de {len(self.image_paths)}...", end="")

        batch_target = []
        batch_context = []
        
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

        for i in range(self.batch_size):
            img_path = self.image_paths[self.current_index + i]
            
            img = cv2.imread(img_path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, self.input_shape, interpolation=self.interp_flag)
            
            img_float = img_resized.astype(np.float32) / 255.0
            img_chw = np.transpose(img_float, (2, 0, 1))
            img_norm = (img_chw - mean) / std
            
            batch_target.append(img_norm)
            
            ctx_norm = np.concatenate([img_norm] * T_FRAMES, axis=0)
            batch_context.append(ctx_norm)

        self.current_index += self.batch_size
        
        target_data = np.ascontiguousarray(np.stack(batch_target))
        context_data = np.ascontiguousarray(np.stack(batch_context))
        
        cuda.memcpy_htod(self.device_target, target_data)
        cuda.memcpy_htod(self.device_context, context_data)
        
        ptrs = []
        for name in names:
            if name == 'input_target':
                ptrs.append(int(self.device_target))
            elif name == 'input_context':
                ptrs.append(int(self.device_context))
                
        return ptrs

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)

# ==========================================================
# Funciones de Construcción
# ==========================================================
def get_interpolation_flag(model_name):
    name_lower = model_name.lower()
    if "bicubica" in name_lower: return cv2.INTER_CUBIC
    elif "lanczos4" in name_lower: return cv2.INTER_LANCZOS4
    elif "nearest" in name_lower: return cv2.INTER_NEAREST
    return cv2.INTER_LINEAR

def build_int8_engine(onnx_path, engine_path):
    interp_flag = get_interpolation_flag(os.path.basename(onnx_path))
    cache_file = engine_path.replace(".engine", ".cache")
    
    print(f"\n[{'='*50}]")
    print(f"Iniciando calibración INT8 Dual-Input para: {os.path.basename(onnx_path)}")
    
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    if not parser.parse_from_file(onnx_path):
        print("ERROR: Falló el parseo del archivo ONNX. Errores:")
        for error in range(parser.num_errors):
            print(parser.get_error(error))
        return

    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)
    
    calibrator = DualInputCalibrator(
        CALIB_IMAGES_DIR, cache_file, BATCH_SIZE, INPUT_SHAPE, interp_flag
    )
    config.int8_calibrator = calibrator

    print("Analizando activaciones y construyendo motor (puede tomar 15-20 minutos)...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine:
        with open(engine_path, "wb") as f:
            f.write(serialized_engine)
        print(f"\nÉxito. Motor INT8 guardado en: {engine_path}")
    else:
        print("\nERROR: La construcción del motor falló.")

if __name__ == "__main__":
    onnx_files = sorted(glob.glob(os.path.join(ONNX_DIR, "*wasrt*.onnx")))
    
    if not onnx_files:
        print(f"No se encontraron modelos WaSR-T en {ONNX_DIR}")
        exit()
        
    for onnx_file in onnx_files:
        basename = os.path.basename(onnx_file).replace(".onnx", "")
        engine_path = os.path.join(ONNX_DIR, f"{basename}_int8.engine")
        
        if not os.path.exists(engine_path):
            build_int8_engine(onnx_file, engine_path)
        else:
            print(f"El motor {engine_path} ya existe. Saltando...")
