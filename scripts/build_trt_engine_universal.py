import os
import gc
import glob
import argparse
import numpy as np
import cv2
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

INTERP_MAP = {
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "lanczos4": cv2.INTER_LANCZOS4,
    "nearest": cv2.INTER_NEAREST,
}


class UniversalCalibrator(trt.IInt8EntropyCalibrator2):
    """Calibrador INT8 compatible con modelos de 1 entrada (SegFormer/eWaSR) o 2 entradas (WaSR-T)."""

    def __init__(self, calib_dir, cache_file, input_shape, interp_flag, num_inputs, max_images=400, t_frames=2):
        super().__init__()
        self.cache_file = cache_file
        self.batch_size = 1
        self.input_shape = input_shape  # (W, H)
        self.interp_flag = interp_flag
        self.num_inputs = num_inputs
        self.t_frames = t_frames

        all_imgs = sorted(glob.glob(os.path.join(calib_dir, "*.*")))
        if not all_imgs:
            raise FileNotFoundError(f"No se encontraron imágenes de calibración en: {calib_dir}")
        self.image_paths = all_imgs[:max_images]
        self.current_index = 0

        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

        w, h = self.input_shape
        target_bytes = self.batch_size * 3 * h * w * 4
        self.device_target = cuda.mem_alloc(int(target_bytes))

        self.device_context = None
        if self.num_inputs == 2:
            context_bytes = self.batch_size * (self.t_frames * 3) * h * w * 4
            self.device_context = cuda.mem_alloc(int(context_bytes))

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.current_index >= len(self.image_paths):
            print()
            return None

        print(f"\r  [INT8 Calib] Imagen {self.current_index + 1}/{len(self.image_paths)}...", end="", flush=True)

        img_path = self.image_paths[self.current_index]
        self.current_index += 1

        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, self.input_shape, interpolation=self.interp_flag)

        img_float = img_resized.astype(np.float32) / 255.0
        img_chw = np.transpose(img_float, (2, 0, 1))
        img_norm = (img_chw - self.mean) / self.std

        target_data = np.ascontiguousarray(np.expand_dims(img_norm, axis=0))
        cuda.memcpy_htod(self.device_target, target_data)

        if self.num_inputs == 1:
            return [int(self.device_target)]

        ctx_norm = np.concatenate([img_norm] * self.t_frames, axis=0)
        context_data = np.ascontiguousarray(np.expand_dims(ctx_norm, axis=0))
        cuda.memcpy_htod(self.device_context, context_data)

        ptrs = []
        for name in names:
            if "context" in name.lower():
                ptrs.append(int(self.device_context))
            else:
                ptrs.append(int(self.device_target))
        return ptrs

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            print(f"  [INT8 Calib] Usando caché existente: {self.cache_file}")
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)

    def free(self):
        if self.device_target is not None:
            self.device_target.free()
            self.device_target = None
        if self.device_context is not None:
            self.device_context.free()
            self.device_context = None


def configure_dynamic_profiles(builder, network, config, input_shape, t_frames=2):
    """Si el ONNX tiene dimensiones dinámicas (-1), fija un perfil explícito para batch=1."""
    w, h = input_shape
    has_dynamic = False
    profile = builder.create_optimization_profile()

    for i in range(network.num_inputs):
        inp = network.get_input(i)
        shape = list(inp.shape)
        if any(d == -1 for d in shape):
            has_dynamic = True
            shape[0] = 1 if shape[0] == -1 else shape[0]
            if len(shape) == 4:
                if shape[1] == -1:
                    shape[1] = (3 * t_frames) if "context" in inp.name.lower() else 3
                shape[2] = h if shape[2] == -1 else shape[2]
                shape[3] = w if shape[3] == -1 else shape[3]
            fixed = tuple(shape)
            print(f"  [Perfil dinámico] {inp.name}: {inp.shape} -> {fixed}")
            profile.set_shape(inp.name, fixed, fixed, fixed)

    if has_dynamic:
        config.add_optimization_profile(profile)


def build_engine(onnx_path, precision, calib_dir, input_shape, interp_flag, max_calib, workspace_mb, t_frames=2):
    base_path = onnx_path.replace(".onnx", "")
    engine_path = f"{base_path}_{precision}.engine"
    cache_path = f"{base_path}_{precision}.cache"

    print(f"\n{'='*60}")
    print(f"Construyendo motor {precision.upper()} para: {os.path.basename(onnx_path)}")
    print(f"Salida: {engine_path}")

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    parser = trt.OnnxParser(network, TRT_LOGGER)

    # parse_from_file resuelve automáticamente archivos externos .onnx.data en el mismo directorio
    if not parser.parse_from_file(onnx_path):
        print("ERROR: Falló el parseo del ONNX:")
        for idx in range(parser.num_errors):
            print(" ", parser.get_error(idx))
        return False

    num_inputs = network.num_inputs
    print(f"  Entradas detectadas ({num_inputs}):")
    for i in range(num_inputs):
        inp = network.get_input(i)
        print(f"    - {inp.name}: {inp.shape} ({inp.dtype})")
    for i in range(network.num_outputs):
        out = network.get_output(i)
        print(f"  Salida: {out.name}: {out.shape} ({out.dtype})")

    configure_dynamic_profiles(builder, network, config, input_shape, t_frames)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)

    calibrator = None
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)
        calibrator = UniversalCalibrator(
            calib_dir=calib_dir,
            cache_file=cache_path,
            input_shape=input_shape,
            interp_flag=interp_flag,
            num_inputs=num_inputs,
            max_images=max_calib,
            t_frames=t_frames,
        )
        config.int8_calibrator = calibrator

    print("Compilando motor TensorRT (esto puede tardar varios minutos)...")
    serialized_engine = builder.build_serialized_network(network, config)

    if calibrator is not None:
        calibrator.free()

    if serialized_engine is None:
        print(f"ERROR: No se pudo construir el motor {precision.upper()}.")
        return False

    with open(engine_path, "wb") as f:
        f.write(serialized_engine)
    print(f"Éxito: Motor guardado en {engine_path} ({os.path.getsize(engine_path) / (1024*1024):.2f} MB)")

    del serialized_engine, parser, config, network, builder, calibrator
    gc.collect()
    return True


def main():
    ap = argparse.ArgumentParser(description="Conversor universal ONNX -> TensorRT Engine (FP16 / INT8)")
    ap.add_argument("--onnx", required=True, help="Ruta al archivo .onnx")
    ap.add_argument("--precision", choices=["fp16", "int8", "both"], default="both", help="Precisión a compilar")
    ap.add_argument(
        "--calib-dir",
        default=os.path.expanduser("~/usv_edge_inference/data/lars_dataset/lars_v1.0.0_images/train/images"),
        help="Directorio de imágenes para calibración INT8",
    )
    ap.add_argument("--max-calib", type=int, default=400, help="Cantidad máxima de imágenes de calibración")
    ap.add_argument("--img-size", type=int, default=512, help="Tamaño de entrada cuadrado (ej. 512)")
    ap.add_argument("--interp", choices=list(INTERP_MAP.keys()), default="bilinear", help="Interpolación para calibración")
    ap.add_argument("--workspace-mb", type=int, default=512, help="Límite de memoria workspace en MB")
    ap.add_argument("--t-frames", type=int, default=2, help="Frames de contexto para modelos dual-input (WaSR-T)")
    args = ap.parse_args()

    onnx_path = os.path.expanduser(args.onnx)
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"No existe el archivo ONNX: {onnx_path}")

    precisions = ["fp16", "int8"] if args.precision == "both" else [args.precision]
    input_shape = (args.img_size, args.img_size)
    interp_flag = INTERP_MAP[args.interp]

    for prec in precisions:
        build_engine(
            onnx_path=onnx_path,
            precision=prec,
            calib_dir=os.path.expanduser(args.calib_dir),
            input_shape=input_shape,
            interp_flag=interp_flag,
            max_calib=args.max_calib,
            workspace_mb=args.workspace_mb,
            t_frames=args.t_frames,
        )


if __name__ == "__main__":
    main()
