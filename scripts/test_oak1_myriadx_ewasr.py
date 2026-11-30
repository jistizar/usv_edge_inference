import os
import time
import signal
import argparse
from datetime import datetime
import cv2
import numpy as np
import depthai as dai

RUNNING = True

def handle_sigint(sig, frame):
    global RUNNING
    RUNNING = False

signal.signal(signal.SIGINT, handle_sigint)
signal.signal(signal.SIGTERM, handle_sigint)

# Colores BGR para OpenCV: 0=Obstáculo (Rojo), 1=Agua (Azul), 2=Cielo (Celeste)
PALETTE = np.array([
    [0, 0, 255],
    [255, 0, 0],
    [255, 255, 0]
], dtype=np.uint8)


def parse_mask_from_tensor(arr):
    """Convierte la salida del Myriad X (NCHW o NHWC, 512x512 o 128x128) a máscara 2D uint8."""
    arr = np.squeeze(arr)
    if arr.ndim == 3:
        if arr.shape[0] == 3:          # [3, H, W]
            mask = np.argmax(arr, axis=0)
        elif arr.shape[-1] == 3:       # [H, W, 3]
            mask = np.argmax(arr, axis=-1)
        else:
            raise ValueError(f"Forma 3D inesperada del tensor: {arr.shape}")
    elif arr.ndim == 1:
        # Respaldo si viene plano desde API v2
        if arr.size == 512 * 512 * 3:
            mask = np.argmax(arr.reshape(3, 512, 512), axis=0)
        elif arr.size == 128 * 128 * 3:
            mask = np.argmax(arr.reshape(3, 128, 128), axis=0)
        else:
            raise ValueError(f"Tamaño plano inesperado: {arr.size}")
    else:
        raise ValueError(f"Forma inesperada del tensor: {arr.shape}")
    return mask.astype(np.uint8)


def extract_nn_tensor(in_nn, is_v3):
    if is_v3 and hasattr(in_nn, "getFirstTensor"):
        return np.array(in_nn.getFirstTensor(), dtype=np.float32)
    layer_name = in_nn.getAllLayerNames()[0]
    raw = np.array(in_nn.getLayerFp16(layer_name), dtype=np.float32)
    dims = in_nn.getAllLayers()[0].dims
    if dims and int(np.prod(dims)) == raw.size:
        return raw.reshape(dims)
    return raw


def run_test(blob_path, ip, out_root, save_video, video_fps, num_threads):
    is_v3 = int(dai.__version__.split(".")[0]) >= 3
    model_tag = os.path.splitext(os.path.basename(blob_path))[0]
    print(f"========================================================")
    print(f"[INFO] DepthAI : v{dai.__version__} ({'API v3' if is_v3 else 'API v2'})")
    print(f"[INFO] Blob    : {model_tag}")
    print(f"[INFO] Cámara  : {ip} | Hilos NN Myriad X: {num_threads}")
    print(f"========================================================")

    writer_raw = None
    writer_mask = None
    if save_video:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = os.path.join(out_root, f"{ts}_myriadx_{model_tag}")
        os.makedirs(session_dir, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        raw_path = os.path.join(session_dir, "seg_001_raw.mkv")
        mask_path = os.path.join(session_dir, "seg_001_mask.mkv")
        writer_raw = cv2.VideoWriter(raw_path, fourcc, video_fps, (512, 512))
        writer_mask = cv2.VideoWriter(mask_path, fourcc, video_fps, (512, 512))
        print(f"[REC] Guardando en: {session_dir}")

    device_info = dai.DeviceInfo(ip)

    if is_v3:
        device = dai.Device(device_info)
        pipeline = dai.Pipeline(device)

        cam = pipeline.create(dai.node.Camera).build()
        cam_out = cam.requestOutput((512, 512), dai.ImgFrame.Type.RGB888p)

        nn = pipeline.create(dai.node.NeuralNetwork)
        nn.setBlobPath(blob_path)
        nn.setNumInferenceThreads(num_threads)
        nn.input.setBlocking(False)
        nn.input.setMaxSize(1)
        cam_out.link(nn.input)

        q_nn = nn.out.createOutputQueue(maxSize=1, blocking=False)
        q_pass = nn.passthrough.createOutputQueue(maxSize=1, blocking=False)
        pipeline.start()
    else:
        pipeline = dai.Pipeline()

        cam = pipeline.create(dai.node.ColorCamera)
        cam.setPreviewSize(512, 512)
        cam.setInterleaved(False)
        cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.RGB)
        cam.setFps(30)

        nn = pipeline.create(dai.node.NeuralNetwork)
        nn.setBlobPath(blob_path)
        nn.setNumInferenceThreads(num_threads)
        nn.input.setBlocking(False)
        nn.input.setQueueSize(1)

        xout_nn = pipeline.create(dai.node.XLinkOut)
        xout_nn.setStreamName("nn")
        xout_pass = pipeline.create(dai.node.XLinkOut)
        xout_pass.setStreamName("pass")

        cam.preview.link(nn.input)
        nn.out.link(xout_nn.input)
        nn.passthrough.link(xout_pass.input)

        device = dai.Device(pipeline, device_info)
        q_nn = device.getOutputQueue("nn", maxSize=1, blocking=False)
        q_pass = device.getOutputQueue("pass", maxSize=1, blocking=False)

    print("[INFO] Inferencia iniciada 100% en Myriad X. Presiona Ctrl+C para salir.")
    frames = 0
    t_window = time.perf_counter()
    last_fps = 0.0
    shape_printed = False

    try:
        while RUNNING:
            in_nn = q_nn.get()
            in_rgb = q_pass.tryGet()

            tensor = extract_nn_tensor(in_nn, is_v3)
            if not shape_printed:
                print(f"[INFO] Tensor recibido desde Myriad X: shape={tensor.shape}, dtype={tensor.dtype}")
                shape_printed = True

            mask = parse_mask_from_tensor(tensor)

            frames += 1
            elapsed = time.perf_counter() - t_window
            if elapsed >= 2.0:
                last_fps = frames / elapsed
                temp = device.getChipTemperature().average
                print(f"[Myriad X] FPS: {last_fps:.2f} | Latencia media: {1000.0/last_fps:.1f} ms | Temp VPU: {temp:.1f} °C")
                frames = 0
                t_window = time.perf_counter()

            if save_video and in_rgb is not None:
                # getCvFrame devuelve BGR cuando viene de ImgFrame RGB888p en DepthAI
                frame_bgr = in_rgb.getCvFrame()
                if frame_bgr.shape[:2] != (512, 512):
                    frame_bgr = cv2.resize(frame_bgr, (512, 512))

                color_mask = PALETTE[mask]
                if color_mask.shape[:2] != (512, 512):
                    color_mask = cv2.resize(color_mask, (512, 512), interpolation=cv2.INTER_NEAREST)

                overlay = cv2.addWeighted(frame_bgr, 0.55, color_mask, 0.45, 0)
                cv2.putText(
                    overlay,
                    f"MyriadX eWaSR | {last_fps:.1f} FPS",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )
                writer_raw.write(frame_bgr)
                writer_mask.write(overlay)
    finally:
        if writer_raw is not None:
            writer_raw.release()
        if writer_mask is not None:
            writer_mask.release()
        if is_v3:
            pipeline.stop()
        device.close()
        print("\n[INFO] Prueba finalizada y archivos cerrados limpiamente.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Benchmark y grabador de eWaSR corriendo 100% en OAK-1 (Myriad X)")
    ap.add_argument("--blob", required=True, help="Ruta al archivo .blob")
    ap.add_argument("--ip", default="169.254.1.222", help="IP de la OAK-1 PoE")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/usv_edge_inference/recordings"))
    ap.add_argument("--no-record", action="store_true", help="Solo medir FPS sin grabar video")
    ap.add_argument("--fps", type=float, default=15.0, help="FPS del contenedor de video")
    ap.add_argument("--threads", type=int, default=2, help="Hilos de inferencia en Myriad X (1 o 2)")
    args = ap.parse_args()

    run_test(
        blob_path=os.path.expanduser(args.blob),
        ip=args.ip,
        out_root=os.path.expanduser(args.out_dir),
        save_video=not args.no_record,
        video_fps=args.fps,
        num_threads=args.threads,
    )
