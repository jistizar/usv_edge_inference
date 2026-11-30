import os
import glob
import json
import time
import argparse
import cv2
import numpy as np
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


def fast_hist(gt, pred, num_classes):
    k = (gt >= 0) & (gt < num_classes)
    return np.bincount(num_classes * gt[k].astype(int) + pred[k].astype(int), minlength=num_classes**2).reshape(
        num_classes, num_classes
    )


def load_engine(engine_path):
    with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        return runtime.deserialize_cuda_engine(f.read())


def allocate_buffers(engine):
    inputs, outputs = {}, {}
    stream = cuda.Stream()
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(engine.get_tensor_shape(name))
        size = trt.volume(shape)
        dtype = trt.nptype(engine.get_tensor_dtype(name))
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        entry = {"host": host_mem, "device": device_mem, "shape": shape}
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            inputs[name] = entry
        else:
            outputs[name] = entry
    return inputs, outputs, stream


def infer_universal(context, inputs, outputs, stream, target_data, context_data=None):
    for name, buf in inputs.items():
        if len(inputs) == 2 and "context" in name.lower():
            np.copyto(buf["host"], context_data.ravel())
        else:
            np.copyto(buf["host"], target_data.ravel())
        cuda.memcpy_htod_async(buf["device"], buf["host"], stream)
        context.set_tensor_address(name, int(buf["device"]))

    out_name, out_buf = next(iter(outputs.items()))
    context.set_tensor_address(out_name, int(out_buf["device"]))

    context.execute_async_v3(stream_handle=stream.handle)
    cuda.memcpy_dtoh_async(out_buf["host"], out_buf["device"], stream)
    stream.synchronize()

    return out_buf["host"].reshape(out_buf["shape"])


def evaluate_engine(engine_path, val_images_dir, val_masks_dir, out_dir, input_shape, interp_flag, num_classes=3, t_frames=2):
    engine_name = os.path.basename(engine_path)
    print(f"\n{'='*60}\nEvaluando: {engine_name}")

    engine = load_engine(engine_path)
    context = engine.create_execution_context()
    inputs, outputs, stream = allocate_buffers(engine)
    is_dual = len(inputs) == 2
    print(f"  Modo detectado: {'Dual-Input (WaSR-T)' if is_dual else 'Single-Input (SegFormer/eWaSR)'}")

    image_paths = sorted(glob.glob(os.path.join(val_images_dir, "*.*")))
    hist = np.zeros((num_classes, num_classes), dtype=np.float64)
    latencies_ms = []

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    t_resize_ms, t_inf_ms, t_post_ms, t_total_ms = [], [], [], []

    for idx, img_path in enumerate(image_paths):
        filename = os.path.basename(img_path)
        mask_path = os.path.join(val_masks_dir, os.path.splitext(filename)[0] + ".png")
        if not os.path.exists(mask_path):
            continue

        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask_resized = cv2.resize(mask, input_shape, interpolation=cv2.INTER_NEAREST)

        # 1. Preprocesamiento (T_resize)
        tp0 = time.perf_counter()
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, input_shape, interpolation=interp_flag)
        img_float = img_resized.astype(np.float32) / 255.0
        img_chw = np.transpose(img_float, (2, 0, 1))
        img_norm = (img_chw - mean) / std
        target_data = np.ascontiguousarray(img_norm)
        context_data = np.ascontiguousarray(np.concatenate([img_norm] * t_frames, axis=0)) if is_dual else None
        tp1 = time.perf_counter()

        # 2. Inferencia GPU TensorRT (T_inference)
        t0 = time.perf_counter()
        pred_logits = infer_universal(context, inputs, outputs, stream, target_data, context_data)
        t1 = time.perf_counter()

        # 3. Postprocesamiento (T_post)
        tq0 = time.perf_counter()
        pred_logits = np.squeeze(pred_logits)  # [C, H_out, W_out]
        pred_mask = np.argmax(pred_logits, axis=0).astype(np.uint8)
        if pred_mask.shape != (input_shape[1], input_shape[0]):
            pred_mask = cv2.resize(pred_mask, input_shape, interpolation=cv2.INTER_NEAREST)
        tq1 = time.perf_counter()

        # Descartar primeros 5 frames de warmup
        if idx >= 5:
            dt_res = (tp1 - tp0) * 1000.0
            dt_inf = (t1 - t0) * 1000.0
            dt_pos = (tq1 - tq0) * 1000.0
            t_resize_ms.append(dt_res)
            t_inf_ms.append(dt_inf)
            t_post_ms.append(dt_pos)
            t_total_ms.append(dt_res + dt_inf + dt_pos)
            latencies_ms.append(dt_inf)

        hist += fast_hist(mask_resized.flatten(), pred_mask.flatten(), num_classes)

    denom = hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist)
    iou = np.divide(np.diag(hist), denom, out=np.zeros_like(denom), where=denom > 0)
    miou = float(np.nanmean(iou))

    avg_res = float(np.mean(t_resize_ms)) if t_resize_ms else 0.0
    avg_inf = float(np.mean(t_inf_ms)) if t_inf_ms else 0.0
    avg_pos = float(np.mean(t_post_ms)) if t_post_ms else 0.0
    avg_tot = float(np.mean(t_total_ms)) if t_total_ms else 0.0
    std_tot = float(np.std(t_total_ms)) if t_total_ms else 0.0
    avg_fps = 1000.0 / avg_tot if avg_tot > 0 else 0.0
    inf_fps = 1000.0 / avg_inf if avg_inf > 0 else 0.0

    print(f"  -> IoU Obstáculo (0): {iou[0]:.4f}")
    print(f"  -> IoU Agua      (1): {iou[1]:.4f}")
    print(f"  -> IoU Cielo     (2): {iou[2]:.4f}")
    print(f"  -> mIoU Global      : {miou:.4f}")
    print(f"  -> T_resize         : {avg_res:.2f} ms")
    print(f"  -> T_inference      : {avg_inf:.2f} ms (FPS inf: {inf_fps:.1f})")
    print(f"  -> T_post           : {avg_pos:.2f} ms")
    print(f"  -> T_total          : {avg_tot:.2f} ± {std_tot:.2f} ms | FPS: {avg_fps:.1f}")

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(engine_name)[0]
    json_path = os.path.join(out_dir, f"metricas_{stem}.json")
    payload = {
        "engine": engine_name,
        "modo_entrada": "dual" if is_dual else "single",
        "metricas": {
            "IoU_Obstaculo": round(float(iou[0]), 4),
            "IoU_Agua": round(float(iou[1]), 4),
            "IoU_Cielo": round(float(iou[2]), 4),
            "mIoU_Global": round(miou, 4),
            "T_resize_ms": round(avg_res, 2),
            "T_inference_ms": round(avg_inf, 2),
            "T_post_ms": round(avg_pos, 2),
            "T_total_mean_ms": round(avg_tot, 2),
            "T_total_std_ms": round(std_tot, 2),
            "FPS_pipeline": round(avg_fps, 1),
            "latencia_promedio_ms": round(avg_inf, 2),
            "FPS": round(inf_fps, 2),
        },
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)
    print(f"  -> Guardado en: {json_path}")


def main():
    ap = argparse.ArgumentParser(description="Evaluador universal de mIoU y FPS para motores TensorRT")
    ap.add_argument("--engine", required=True, help="Ruta a un archivo .engine específico")
    ap.add_argument(
        "--val-images",
        default=os.path.expanduser("~/usv_edge_inference/data/lars_dataset/lars_v1.0.0_images/val/images"),
    )
    ap.add_argument(
        "--val-masks",
        default=os.path.expanduser("~/usv_edge_inference/data/lars_dataset/lars_v1.0.0_annotations/val/semantic_masks"),
    )
    ap.add_argument(
        "--out-dir",
        default=os.path.expanduser("~/usv_edge_inference/results/json_metrics"),
    )
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--interp", choices=list(INTERP_MAP.keys()), default="bilinear")
    args = ap.parse_args()

    evaluate_engine(
        engine_path=os.path.expanduser(args.engine),
        val_images_dir=os.path.expanduser(args.val_images),
        val_masks_dir=os.path.expanduser(args.val_masks),
        out_dir=os.path.expanduser(args.out_dir),
        input_shape=(args.img_size, args.img_size),
        interp_flag=INTERP_MAP[args.interp],
    )


if __name__ == "__main__":
    main()
