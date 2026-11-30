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


class KerasNHWCCalibrator(trt.IInt8EntropyCalibrator2):
    """Calibrador INT8 para modelos Keras NHWC [1, H, W, 3] con entrada RGB en rango [0, 255]."""

    def __init__(self, calib_dir, cache_file, input_shape, interp_flag, max_images=400):
        super().__init__()
        self.cache_file = cache_file
        self.batch_size = 1
        self.input_shape = input_shape  # (W, H)
        self.interp_flag = interp_flag

        all_imgs = sorted(glob.glob(os.path.join(calib_dir, "*.*")))
        if not all_imgs:
            raise FileNotFoundError(f"No se encontraron imágenes de calibración en: {calib_dir}")
        self.image_paths = all_imgs[:max_images]
        self.current_index = 0

        w, h = self.input_shape
        self.device_input = cuda.mem_alloc(int(self.batch_size * h * w * 3 * 4))

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.current_index >= len(self.image_paths):
            print()
            return None

        print(f"\r  [INT8 Calib NHWC] Imagen {self.current_index + 1}/{len(self.image_paths)}...", end="", flush=True)

        img_path = self.image_paths[self.current_index]
        self.current_index += 1

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, self.input_shape, interpolation=self.interp_flag)

        # Keras eWaSR incluye preprocess_input internamente -> enviar float32 en [0, 255] NHWC
        batch_data = np.ascontiguousarray(np.expand_dims(img_resized.astype(np.float32), axis=0))
        cuda.memcpy_htod(self.device_input, batch_data)
        return [int(self.device_input)]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            print(f"  [INT8 Calib NHWC] Usando caché existente: {self.cache_file}")
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)

    def free(self):
        if self.device_input is not None:
            self.device_input.free()
            self.device_input = None


def build_engine(onnx_path, precision, calib_dir, input_shape, interp_flag, max_calib, workspace_mb):
    base_path = onnx_path.replace(".onnx", "")
    engine_path = f"{base_path}_{precision}.engine"
    cache_path = f"{base_path}_{precision}.cache"

    print(f"\n{'='*60}")
    print(f"Construyendo motor {precision.upper()} (Keras NHWC) para: {os.path.basename(onnx_path)}")
    print(f"Salida: {engine_path}")

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    parser = trt.OnnxParser(network, TRT_LOGGER)

    if not parser.parse_from_file(onnx_path):
        print("ERROR: Falló el parseo del ONNX:")
        for idx in range(parser.num_errors):
            print(" ", parser.get_error(idx))
        return False

    for i in range(network.num_inputs):
        inp = network.get_input(i)
        print(f"  Entrada: {inp.name}: {inp.shape} ({inp.dtype})")
    for i in range(network.num_outputs):
        out = network.get_output(i)
        print(f"  Salida : {out.name}: {out.shape} ({out.dtype})")

    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)

    calibrator = None
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)
        calibrator = KerasNHWCCalibrator(
            calib_dir=calib_dir,
            cache_file=cache_path,
            input_shape=input_shape,
            interp_flag=interp_flag,
            max_images=max_calib,
        )
        config.int8_calibrator = calibrator

    print("Compilando motor TensorRT...")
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
    ap = argparse.ArgumentParser(description="Conversor ONNX (Keras NHWC) -> TensorRT Engine (FP16 / INT8)")
    ap.add_argument("--onnx", required=True, help="Ruta al archivo .onnx")
    ap.add_argument("--precision", choices=["fp16", "int8"], required=True, help="Precisión a compilar")
    ap.add_argument(
        "--calib-dir",
        default=os.path.expanduser("~/usv_edge_inference/data/lars_dataset/lars_v1.0.0_images/train/images"),
    )
    ap.add_argument("--max-calib", type=int, default=400)
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--interp", choices=list(INTERP_MAP.keys()), default="bilinear")
    ap.add_argument("--workspace-mb", type=int, default=256)
    args = ap.parse_args()

    build_engine(
        onnx_path=os.path.expanduser(args.onnx),
        precision=args.precision,
        calib_dir=os.path.expanduser(args.calib_dir),
        input_shape=(args.img_size, args.img_size),
        interp_flag=INTERP_MAP[args.interp],
        max_calib=args.max_calib,
        workspace_mb=args.workspace_mb,
    )


if __name__ == "__main__":
    main()
