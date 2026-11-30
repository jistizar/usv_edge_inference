# USV Edge Inference — Segmentación Semántica en Tiempo Real (Jetson Orin Nano + OAK-1 PoE)

Sistema embebido de percepción visual para vehículos de superficie no tripulados (**USV**) basado en **NVIDIA Jetson Orin Nano** y cámara inteligente **Luxonis OAK-1 PoE**. Ejecuta segmentación semántica en tiempo real ($512 \times 512$, 3 clases: Obstáculos, Agua y Cielo) acelerada con **TensorRT 10.3** (FP16 / INT8), grabación dual segmentada en `.mkv` (`raw` + `mask`) y registro paralelo de telemetría de hardware (`tegrastats`).

---

## Características principales

- **14 motores TensorRT validados sobre LaRS:** Comparativa homogénea de precisión (`mIoU`, `IoU Obstáculos`) y latencia desglosada por etapa ($T_{\text{resize}}$, $T_{\text{inference}}$, $T_{\text{post}}$, $T_{\text{total}} \pm \sigma$ y FPS de pipeline).
- **Validación operativa en río:** 7 modelos evaluados en campo durante **101.8 minutos** de navegación continua (**55 pares de segmentos `.mkv`**), sosteniendo ~30.1 FPS estables en el techo del sensor OAK-1 PoE.
- **Orquestación robusta en campo:** Ejecución en segundo plano con `tmux` (`run_lake_mission.sh`), tolerante a desconexiones SSH/Wi-Fi y cortes abruptos gracias al formato Matroska segmentado.
- **Soporte multi-formato:** Modelos PyTorch NCHW (single-input y temporal dual-input `WaSR-T`), modelos Keras NHWC (`eWaSR` MobileNetV2) y pruebas embebidas en VPU Myriad X (`.blob`).

---

## Resultados resumidos (Jetson Orin Nano, $512 \times 512$)

| Modelo (Engine) | mIoU | IoU Obs. | $T_{\text{total}}$ (ms) | FPS Pipeline | FPS Campo (OAK-1) | Potencia río (W) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `teacher_segformer_b5_fp16` | **0.9707** | **0.9514** | 259.43 | 3.9 | -- | -- |
| `kd_wasrt_mnv4_fp16` | **0.9703** | **0.9499** | 60.02 | 16.7 | -- | -- |
| `kd_wasrt_mnv4_int8` | 0.9673 | 0.9449 | 41.19 | 24.3 | 30.17 | 11.26 |
| `ewasr_resnet18_ce_fp16` | 0.9641 | 0.9408 | 25.30 | 39.5 | 30.10 | 10.34 |
| `kd_segformer_b0_fp16` | 0.9631 | 0.9376 | 23.42 | 42.7 | 30.11 | 10.76 |
| `ewasr_mnv2_keras_fp16` | 0.9622 | 0.9351 | 11.40 | 87.7 | 30.13 | 8.84 |
| `baseline_deeplabv3_mnv4_fp16` | 0.9583 | 0.9277 | 25.48 | 39.3 | 30.12 | 10.41 |
| `baseline_stdc1_fp16` | 0.9379 | 0.8940 | 14.94 | 66.9 | 30.14 | **8.03** |
| `kd_bisenetv2_a70_t20_fp16` | 0.9351 | 0.8924 | 16.13 | 62.0 | 30.11 | 8.34 |

---

## Arquitectura de hardware (Caja de control)

- **Cómputo:** NVIDIA Jetson Orin Nano (4 GB, almacenamiento SSD NVMe).
- **Sensor:** Luxonis OAK-1 PoE (IP por defecto `169.254.1.222`, flujo RGB 30 FPS).
- **Alimentación desde batería LiPo (XT60):**
  - **Regulador DC-DC con LCD (Buck 12 V / 5 A):** Alimenta la Jetson Orin Nano.
  - **Convertidor Boost DC-DC (400 W / 15 A, salida 35–48 V):** Alimenta la cámara a través del inyector PoE pasivo (pines 4–5 positivo, 7–8 retorno).

---

## Estructura del repositorio

```text
usv_edge_inference/
├── CMakeLists.txt                  # Compilación de perfiladores C++/CUDA
├── src/                            # Perfiladores nativos C++/CUDA (OAK-1, USB, WaSR-T)
├── scripts/
│   ├── 01_setup_hardware.sh        # Configuración inicial de energía/relojes en Jetson
│   ├── run_lake_mission.sh         # Orquestador de misión en campo (tmux + tegrastats)
│   ├── build_trt_engine_universal.py   # Compilación ONNX -> TensorRT (NCHW)
│   ├── build_trt_keras_nhwc.py     # Compilación ONNX -> TensorRT (Keras NHWC)
│   ├── build_int8_wasrt.py         # Calibración INT8 para WaSR-T
│   ├── eval_miou_trt_universal.py  # Evaluación mIoU + latencia 3 fases (NCHW)
│   ├── eval_miou_trt_keras_nhwc.py # Evaluación mIoU + latencia 3 fases (Keras NHWC)
│   └── test_oak1_myriadx_ewasr.py  # Prueba de inferencia embebida en Myriad X (.blob)
├── results/
│   └── json_metrics/               # Reportes JSON de mIoU y latencia de los 14 motores
├── models/                         # (Vacía en Git) Colocar aquí .onnx y compilar .engine
├── data/                           # (Vacía en Git) Colocar aquí el dataset LaRS
└── recordings/                     # (Vacía en Git) Salida local de videos .mkv y logs
```

---

## Instalación rápida en una Jetson Orin Nano

### 1. Clonar el repositorio y crear el entorno
```bash
git clone https://github.com/<TU_USUARIO>/usv_edge_inference.git ~/usv_edge_inference
cd ~/usv_edge_inference
chmod +x scripts/run_lake_mission.sh scripts/01_setup_hardware.sh

sudo apt update && sudo apt install -y tmux
conda create -n torch python=3.10 -y
conda activate torch
pip install depthai pycuda opencv-python numpy pandas
```

### 2. Descargar modelos ONNX y compilar motores `.engine`
> **Importante:** Los archivos `.engine` de TensorRT dependen de la GPU y versión exacta de TensorRT/CUDA. Descarga los `.onnx` desde la sección **Releases** de este repositorio dentro de `models/` y compílalos localmente:

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=~/usv_edge_inference/models/<modelo>.onnx \
  --saveEngine=~/usv_edge_inference/models/<modelo>_fp16.engine \
  --fp16
```

### 3. Ejecutar una misión en campo
```bash
# Sintaxis: run_lake_mission.sh <modelo> <duracion_segmento_s> <calidad>
~/usv_edge_inference/scripts/run_lake_mission.sh ewasr_r18 120 25

# Ver inferencia en vivo:
tmux attach -t usv_mission
```
- **Salir sin detener la grabación:** `Ctrl+B` y luego `D`.
- **Detener y cerrar videos limpio:** `Ctrl+C` dentro de `tmux` (o `tmux send-keys -t usv_mission C-c`).
- **Apagar la Jetson de forma segura:** `sudo shutdown -h now`.

### 4. Reproducir evaluación offline sobre LaRS
```bash
conda activate torch
python3 scripts/eval_miou_trt_universal.py --engine models/<modelo>.engine
```

---

## Documentación
Consulta el **Informe Técnico (Parte 2)** y el **Manual de Usuario y Despliegue** incluidos en la documentación del proyecto para el diagrama eléctrico completo de la caja de control, el análisis de factibilidad Myriad X vs. Jetson y la guía de solución de problemas.