#!/usr/bin/env bash
# Скачивает GGML-модель Whisper для whisper.cpp в ./models
#
# Использование: ./download-model.sh [модель]
#   базовые:      tiny | base | small | medium | large-v3
#   быстрая:      large-v3-turbo
#   квантованные: small-q8_0 | medium-q5_0 | large-v3-turbo-q8_0 | ...
# Полный список файлов: https://huggingface.co/ggerganov/whisper.cpp/tree/main
set -euo pipefail

MODEL="${1:-small}"
# Кладём модель рядом со скриптом, а не в текущую папку — так путь
# models/ggml-*.bin из .env остаётся верным, откуда бы скрипт ни запустили.
DEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/models"
URL="https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-${MODEL}.bin"

mkdir -p "$DEST_DIR"
OUT="${DEST_DIR}/ggml-${MODEL}.bin"
TMP="${OUT}.part"

if [ -f "$OUT" ]; then
  echo "Модель уже есть: $OUT"
  exit 0
fi

# Качаем во временный файл: прерванная загрузка не оставит битую «готовую» модель.
trap 'rm -f "$TMP"' EXIT

echo "Скачиваю ggml-${MODEL}.bin..."
if command -v curl >/dev/null; then
  curl -L --fail -o "$TMP" "$URL"
else
  wget -O "$TMP" "$URL"
fi
mv "$TMP" "$OUT"
echo "Готово: $OUT"
