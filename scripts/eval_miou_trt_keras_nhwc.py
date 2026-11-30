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
    in_buf, out_buf = None, None
    stream = cuda.Stream()
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(engine.get_tensor_shape(name))
        size = trt.volume(shape)
        dtype = trt.nptype(engine.get_tensor_dtype(name))
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        entry = {"name": name, "host": host_mem, "device": device_mem, "shape": shape}
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            in_buf = entry
        else:
            out_buf = entry
    return in_buf, out_buf, stream


def evaluate_engine(engine_path, val_images_dir, val_masks_dir, out_dir, input_shape, interp_flag, num_classes=3):
    engine_name = os.path.basename(engine_path)
    print(f"\n{'='*60}\nEvaluando (Keras NHWC): {engine_name}")

    engine = load_engine(engine_path)
    context = engine.create_execution_context()
    in_buf, out_buf, stream = allocate_buffers(engine)
    print(f"  Entrada: {in_buf['name']} {in_buf['shape']} | Salida: {out_buf['name']} {out_buf['shape']}")

    image_paths = sorted(glob.glob(os.path.join(val_images_dir, "*.*")))
    hist = np.zeros((num_classes, num_classes), dtype=np.float64)
    latencies_ms = []
    t_resize_ms, t_inf_ms, t_post_ms, t_total_ms = [], [], [], []

    for idx, img_path in enumerate(image_paths):
        filename = os.path.basename(img_path)
        mask_path = os.path.join(val_masks_dir, os.path.splitext(filename)[0] + ".png")
        if not os.path.exists(mask_path):
            continue

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        tp0 = time.perf_counter()
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, input_shape, interpolation=interp_flag)
        input_data = np.ascontiguousarray(img_resized.astype(np.float32))

        tp1 = time.perf_counter()
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        mask_resized = cv2.resize(mask, input_shape, interpolation=cv2.INTER_NEAREST)

        t0 = time.perf_counter()
        np.copyto(in_buf["host"], input_data.ravel())
        cuda.memcpy_htod_async(in_buf["device"], in_buf["host"], stream)
        context.set_tensor_address(in_buf["name"], int(in_buf["device"]))
        context.set_tensor_address(out_buf["name"], int(out_buf["device"]))
        context.execute_async_v3(stream_handle=stream.handle)
        cuda.memcpy_dtoh_async(out_buf["host"], out_buf["device"], stream)
        stream.synchronize()
        t1 = time.perf_counter()

        tq0 = time.perf_counter()
        pred = np.squeeze(out_buf["host"].reshape(out_buf["shape"]))  # [H, W, C]
        pred_mask = np.argmax(pred, axis=-1).astype(np.uint8)
        tq1 = time.perf_counter()

        if idx >= 5:
            dt_res = (tp1 - tp0) * 1000.0
            dt_inf = (t1 - t0) * 1000.0
            dt_pos = (tq1 - tq0) * 1000.0
            t_resize_ms.append(dt_res)
            t_inf_ms.append(dt_inf)
            t_post_ms.append(dt_pos)
            t_total_ms.append(dt_res + dt_inf + dt_pos)
            latencies_ms.append(dt_inf)

        valid = (mask_resized != 255) & (mask_resized != 4)
        hist += fast_hist(mask_resized[valid].flatten(), pred_mask[valid].flatten(), num_classes)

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
        "formato": "keras_nhwc",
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
    ap = argparse.ArgumentParser(description="Evaluador de mIoU y FPS para motores TensorRT (Keras NHWC)")
    ap.add_argument("--engine", required=True)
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
