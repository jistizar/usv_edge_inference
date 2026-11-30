#!/bin/bash
# Activa el perfil de máximo rendimiento (MAXN_SUPER)
echo "================================================"
echo " Desbloqueando potencia máxima (Modo 2)..."
echo "================================================"

sudo nvpmodel -m 2
sudo jetson_clocks

echo "================================================"
echo " Verificación del estado actual:"
sudo nvpmodel -q
echo "================================================"
