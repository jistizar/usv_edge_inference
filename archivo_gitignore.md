# ============================================================
# Modelos pesados y binarios específicos de hardware
# (Alojar los .onnx en GitHub Releases / Drive; compilar .engine localmente)
# ============================================================
models/*.onnx
models/*.onnx.data
models/*.engine
models/*.cache
models/*.pth
models/*.pt
models/*.h5
models/*.blob
models/*.bin
models/*.xml

# ============================================================
# Compilación C++/CUDA (CMake)
# ============================================================
build/
*.o
*.so
*.a

# ============================================================
# Datasets y grabaciones pesadas de campo
# ============================================================
data/*
!data/.gitkeep
recordings/*
!recordings/.gitkeep

# Videos y archivos multimedia pesados
*.mkv
*.mp4
*.avi
*.mov
*.tar.gz
*.zip

# ============================================================
# Archivos temporales, respaldos locales y cachés
# ============================================================
*.bak
*.bak2
*.save
*.swp
*~
__pycache__/
*.py[cod]
.ipynb_checkpoints/
.vscode/
.DS_Store
Thumbs.db