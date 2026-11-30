#!/usr/bin/env bash
set -e

SESSION="usv_mission"
BASE_DIR="$HOME/usv_edge_inference"
BUILD_DIR="$BASE_DIR/build"
MODELS_DIR="$BASE_DIR/models"
REC_DIR="$BASE_DIR/recordings"
OAK_IP="169.254.1.222"

MODEL="${1:-ewasr}"        # ewasr | wasrt | segformer | base_segformer_b0 | base_wasrt | teacher_b5 | deeplabv3 | stdc1 | bisenetv2 | ewasr_r18
SEG_SEC="${2:-120}"        # duración de cada segmento .mkv en segundos
VID_FPS="${3:-25}"         # FPS del contenedor de video

case "$MODEL" in
  ewasr)
    BIN="$BUILD_DIR/usv_oak1_recorder_keras_nhwc"
    ENGINE="$MODELS_DIR/ewasr_best_model_eWaSR_512x512_Bilineal_seed42_fp16.engine"
    ;;
  wasrt)
    BIN="$BUILD_DIR/usv_oak1_dual_recorder"
    ENGINE="$MODELS_DIR/kd_wasrt_mnv4_int8.engine"
    ;;
  segformer)
    BIN="$BUILD_DIR/usv_oak1_dual_recorder"
    ENGINE="$MODELS_DIR/kd_segformer_b0_fp16.engine"
    ;;
  base_segformer_b0)
    BIN="$BUILD_DIR/usv_oak1_dual_recorder"
    ENGINE="$MODELS_DIR/baseline_segformer_b0_fp16.engine"
    ;;
  base_wasrt)
    BIN="$BUILD_DIR/usv_oak1_dual_recorder"
    ENGINE="$MODELS_DIR/baseline_wasrt_mnv4_fp16.engine"
    ;;
  teacher_b5)
    BIN="$BUILD_DIR/usv_oak1_dual_recorder"
    ENGINE="$MODELS_DIR/teacher_segformer_b5_fp16.engine"
    ;;
  deeplabv3)
    BIN="$BUILD_DIR/usv_oak1_dual_recorder"
    ENGINE="$MODELS_DIR/baseline_deeplabv3_mnv4_fp16.engine"
    ;;
  stdc1)
    BIN="$BUILD_DIR/usv_oak1_dual_recorder"
    ENGINE="$MODELS_DIR/baseline_stdc1_fp16.engine"
    ;;
  bisenetv2)
    BIN="$BUILD_DIR/usv_oak1_dual_recorder"
    ENGINE="$MODELS_DIR/kd_bisenetv2_a70_t20_fp16.engine"
    ;;
  ewasr_r18)
    BIN="$BUILD_DIR/usv_oak1_dual_recorder"
    ENGINE="$MODELS_DIR/ewasr_resnet18_512x512_Bilinear_ce_seed42_fp16.engine"
    ;;
  *)
    echo "Uso: $0 [ewasr|wasrt|segformer|base_segformer_b0|base_wasrt|teacher_b5|deeplabv3|stdc1|bisenetv2|ewasr_r18] [seg_sec=120] [fps=25]"
    exit 1
    ;;
esac

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "[AVISO] Ya existe una sesión '$SESSION' activa."
  echo "  -> Para verla   : tmux attach -t $SESSION"
  echo "  -> Para cerrarla: tmux send-keys -t $SESSION C-c"
  exit 1
fi

if [ ! -x "$BIN" ]; then
  echo "[ERROR] No se encontró el binario ejecutable: $BIN"
  exit 1
fi

if [ ! -f "$ENGINE" ]; then
  echo "[ERROR] No se encontró el motor TensorRT: $ENGINE"
  echo "Motores disponibles en $MODELS_DIR:"
  ls -1 "$MODELS_DIR"/*.engine
  exit 1
fi

echo "=== Verificación previa al despliegue ==="
echo "Espacio libre en disco:"
df -h "$HOME" | tail -n 1

echo -n "Comprobando conexión con OAK-1 PoE ($OAK_IP)... "
if ping -c 1 -W 2 "$OAK_IP" >/dev/null 2>&1; then
  echo "OK"
else
  echo "FALLÓ (verifica alimentación PoE y cable Ethernet)"
  exit 1
fi

mkdir -p "$REC_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$REC_DIR/mission_${STAMP}_${MODEL}.log"
TEGRA_LOG="$REC_DIR/tegrastats_${STAMP}_${MODEL}.log"

CMD="tegrastats --interval 2000 --logfile '$TEGRA_LOG' & TPID=\$!; trap 'kill \$TPID 2>/dev/null' EXIT INT TERM; cd '$BUILD_DIR' && stdbuf -oL -eL '$BIN' '$ENGINE' '$REC_DIR' '$SEG_SEC' '$VID_FPS' 2>&1 | tee -a '$LOG_FILE'; kill \$TPID 2>/dev/null"

tmux new-session -d -s "$SESSION" "$CMD"

echo "========================================================"
echo "[OK] Misión iniciada en segundo plano (tmux: $SESSION)"
echo "     Modelo : $MODEL"
echo "     Log    : $LOG_FILE"
echo "     Térmica: $TEGRA_LOG"
echo "========================================================"
echo "Comandos útiles:"
echo "  Ver en vivo      : tmux attach -t $SESSION"
echo "  Ver temperatura  : tail -f $TEGRA_LOG"
echo "  Salir sin parar  : Ctrl+B y luego D"
echo "  Detener y cerrar : tmux send-keys -t $SESSION C-c"
