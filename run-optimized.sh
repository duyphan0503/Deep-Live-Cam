#!/usr/bin/env bash
set -euo pipefail

# Deep-Live-Cam Optimized Launcher for RTX 3050 4GB (TensorRT)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${SCRIPT_DIR}/venv/bin/python"

# Đảm bảo nạp đầy đủ các thư viện AI từ venv
ALL_SO_DIRS=$(find "${SCRIPT_DIR}/venv/lib" -name "*.so*" -printf '%h\n' | sort -u | tr '\n' ':')
export LD_LIBRARY_PATH="${ALL_SO_DIRS}${LD_LIBRARY_PATH:-}"

echo "🚀 Đang khởi chạy Deep-Live-Cam với engine TensorRT..."
echo "📊 Hiệu năng ước tính: 30-45 FPS thực tế (Inference: 47 FPS)"
echo "💡 Lần đầu chạy sẽ mất 1-2 phút để tối ưu model, hãy kiên nhẫn."

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/run.py" \
    --execution-provider tensorrt cuda \
    --execution-threads 4 \
    --frame-processor face_swapper \
    --max-memory 3 \
    "$@"
