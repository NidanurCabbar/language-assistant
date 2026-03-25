#!/bin/bash
# ============================================================
#  Piper TTS Model İndirici
#  Belirtilen diller için Piper modellerini indirir
#
#  Kullanim:
#    bash download_piper_models.sh ko ja
#    bash download_piper_models.sh en tr ko ja
# ============================================================
set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BASE_URL="https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Model haritası: dil_kodu -> dizin/model_adı
declare -A MODEL_MAP
MODEL_MAP[en]="en/en_US/lessac/medium/en_US-lessac-medium"
MODEL_MAP[tr]="tr/tr_TR/dfki/medium/tr_TR-dfki-medium"
MODEL_MAP[ko]="ko/ko_KR/kss/medium/ko_KR-kss-medium"
MODEL_MAP[ja]="ja/ja_JP/kokoro/medium/ja_JP-kokoro-medium-v1.1"

# Kısa dizin adları
declare -A DIR_MAP
DIR_MAP[en]="en"
DIR_MAP[tr]="tr"
DIR_MAP[ko]="ko"
DIR_MAP[ja]="ja"

# Dosya adları
declare -A FILE_MAP
FILE_MAP[en]="en_US-lessac-medium"
FILE_MAP[tr]="tr_TR-dfki-medium"
FILE_MAP[ko]="ko_KR-kss-medium"
FILE_MAP[ja]="ja_JP-kokoro-medium-v1.1"

download_model() {
    local lang=$1
    local model_path="${MODEL_MAP[$lang]}"
    local dir_name="${DIR_MAP[$lang]}"
    local file_name="${FILE_MAP[$lang]}"
    local dest_dir="$PROJECT_DIR/models/piper/$dir_name"

    mkdir -p "$dest_dir"

    echo -e "\n${YELLOW}[$lang]${NC} $file_name indiriliyor..."

    # ONNX model
    if [ -f "$dest_dir/${file_name}.onnx" ]; then
        echo -e "  ${GREEN}[MEVCUT]${NC} ${file_name}.onnx"
    else
        echo "  Indiriliyor: ${file_name}.onnx ..."
        curl -fsSL -o "$dest_dir/${file_name}.onnx" \
            "${BASE_URL}/${model_path}.onnx" || {
            echo "  [HATA] Model indirilemedi!"
            return 1
        }
        echo -e "  ${GREEN}[OK]${NC} ${file_name}.onnx"
    fi

    # JSON config
    if [ -f "$dest_dir/${file_name}.onnx.json" ]; then
        echo -e "  ${GREEN}[MEVCUT]${NC} ${file_name}.onnx.json"
    else
        echo "  Indiriliyor: ${file_name}.onnx.json ..."
        curl -fsSL -o "$dest_dir/${file_name}.onnx.json" \
            "${BASE_URL}/${model_path}.onnx.json" || {
            echo "  [UYARI] Config indirilemedi"
        }
        echo -e "  ${GREEN}[OK]${NC} ${file_name}.onnx.json"
    fi
}

# Parametre kontrolü
if [ $# -eq 0 ]; then
    echo "Kullanim: $0 <dil_kodu> [dil_kodu...]"
    echo "Ornekler:"
    echo "  $0 ko ja        # Korece ve Japonca"
    echo "  $0 en tr ko ja  # Tum diller"
    echo ""
    echo "Desteklenen: en, tr, ko, ja"
    exit 1
fi

echo "============================================"
echo "  Piper TTS Model Indirici"
echo "============================================"

for lang in "$@"; do
    if [ -z "${MODEL_MAP[$lang]}" ]; then
        echo "[HATA] Bilinmeyen dil: $lang (desteklenen: en, tr, ko, ja)"
        continue
    fi
    download_model "$lang"
done

echo -e "\n============================================"
echo -e "  ${GREEN}Tamamlandi!${NC}"
echo "============================================"

# Boyut raporu
echo ""
echo "  Indirilen modeller:"
for lang in "$@"; do
    dir="$PROJECT_DIR/models/piper/${DIR_MAP[$lang]}"
    if [ -d "$dir" ]; then
        size=$(du -sh "$dir" 2>/dev/null | cut -f1)
        echo "    $lang: $size"
    fi
done
echo ""
