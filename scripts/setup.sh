#!/bin/bash
# ============================================================
#  Language Learning Assistant - Tam Kurulum Scripti
#  Hedef: Raspberry Pi 5 (4GB RAM) + Hailo-8 AI HAT+
# ============================================================
set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"

log() { echo -e "${BLUE}[SETUP]${NC} $1"; }
ok()  { echo -e "${GREEN}[  OK ]${NC} $1"; }
warn(){ echo -e "${YELLOW}[WARN]${NC} $1"; }
err() { echo -e "${RED}[FAIL]${NC} $1"; }

echo "============================================"
echo "  Dil Ogrenme Asistani - Kurulum"
echo "  $(date)"
echo "============================================"

# --- 1. Sistem Paketleri ---
log "Sistem paketleri kuruluyor..."
sudo apt update -qq
sudo apt install -y -qq \
    python3-dev python3-venv python3-pip \
    portaudio19-dev libsndfile1 ffmpeg \
    espeak-ng alsa-utils curl git

ok "Sistem paketleri kuruldu"

# --- 2. Hailo Sürücüleri ---
log "Hailo suruculeri kontrol ediliyor..."
if command -v hailortcli &>/dev/null; then
    ok "Hailo runtime mevcut: $(hailortcli fw-control identify 2>/dev/null | head -1)"
else
    warn "Hailo runtime bulunamadi"
    log "hailo-all kuruluyor (bu uzun surebilir)..."
    if [ -f /usr/bin/apt ]; then
        # Raspberry Pi OS repo'sunda varsa
        sudo apt install -y hailo-all 2>/dev/null || {
            warn "hailo-all apt ile kurulamadi"
            warn "Manuel kurulum: https://hailo.ai/developer-zone/"
        }
    fi
fi

# --- 3. Python Sanal Ortam ---
log "Python sanal ortam olusturuluyor..."
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel setuptools -q
pip install -r "$PROJECT_DIR/requirements.txt" -q
ok "Python ortami hazir ($VENV_DIR)"

# --- 4. Ollama ---
log "Ollama kuruluyor..."
if command -v ollama &>/dev/null; then
    ok "Ollama zaten kurulu"
else
    curl -fsSL https://ollama.ai/install.sh | sh
    ok "Ollama kuruldu"
fi

log "Ollama servisi baslatiliyor..."
sudo systemctl enable ollama 2>/dev/null || true
sudo systemctl start ollama 2>/dev/null || ollama serve &>/dev/null &
sleep 3

log "gemma2:2b modeli indiriliyor (~1.5GB)..."
ollama pull gemma2:2b
ok "gemma2:2b hazir"

# --- 5. Piper TTS ---
log "Piper TTS kuruluyor..."
PIPER_VERSION="2023.11.14-2"
PIPER_DIR="/opt/piper"

if [ ! -f /usr/local/bin/piper ]; then
    ARCH=$(uname -m)
    if [ "$ARCH" = "aarch64" ]; then
        PIPER_URL="https://github.com/rhasspy/piper/releases/download/${PIPER_VERSION}/piper_linux_aarch64.tar.gz"
    else
        PIPER_URL="https://github.com/rhasspy/piper/releases/download/${PIPER_VERSION}/piper_linux_x86_64.tar.gz"
    fi

    sudo mkdir -p "$PIPER_DIR"
    curl -fsSL "$PIPER_URL" | sudo tar xz -C /opt/
    sudo ln -sf /opt/piper/piper /usr/local/bin/piper
    ok "Piper kuruldu"
else
    ok "Piper zaten kurulu"
fi

# --- 6. Piper TTS Modellerini İndir ---
log "TTS modelleri indiriliyor..."
PIPER_MODEL_URL="https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"

download_piper_model() {
    local lang_dir="$1"
    local model_name="$2"
    local model_path="$PROJECT_DIR/models/piper/$lang_dir"

    mkdir -p "$model_path"
    if [ ! -f "$model_path/${model_name}.onnx" ]; then
        log "  -> $model_name indiriliyor..."
        curl -fsSL -o "$model_path/${model_name}.onnx" \
            "${PIPER_MODEL_URL}/${model_name}/${model_name}.onnx" 2>/dev/null || \
            warn "Model indirilemedi: $model_name"
        curl -fsSL -o "$model_path/${model_name}.onnx.json" \
            "${PIPER_MODEL_URL}/${model_name}/${model_name}.onnx.json" 2>/dev/null || true
    else
        ok "  $model_name zaten mevcut"
    fi
}

download_piper_model "en" "en_US-lessac-medium"
download_piper_model "tr" "tr_TR-dfki-medium"
download_piper_model "ko" "ko_KR-kss-medium"
download_piper_model "ja" "ja_JP-kokoro-medium-v1.1"

# --- 7. Whisper Modeli ---
log "Faster-Whisper modeli on-yuklemesi..."
source "$VENV_DIR/bin/activate"
python3 -c "
from faster_whisper import WhisperModel
print('Whisper small modeli indiriliyor...')
model = WhisperModel('small', device='cpu', compute_type='int8',
                      download_root='$PROJECT_DIR/models/whisper')
print('Whisper modeli hazir!')
" || warn "Whisper model indirme basarisiz (sonra otomatik indirilecek)"

# --- 8. Systemd Servisi ---
log "Systemd servisi olusturuluyor..."
sudo tee /etc/systemd/system/lang-assistant.service > /dev/null << SVCEOF
[Unit]
Description=Language Learning Assistant
After=network.target ollama.service
Wants=ollama.service

[Service]
Type=simple
User=$USER
WorkingDirectory=$PROJECT_DIR
Environment=PATH=$VENV_DIR/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=$VENV_DIR/bin/python3 src/main.py
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
SVCEOF

sudo systemctl daemon-reload
sudo systemctl enable lang-assistant
ok "Systemd servisi olusturuldu"

# --- 9. Ses Testi ---
log "Ses cihazlari kontrol ediliyor..."
arecord -l 2>/dev/null && ok "Mikrofon algilandi" || warn "Mikrofon bulunamadi"
aplay -l 2>/dev/null && ok "Hoparlor algilandi" || warn "Hoparlor bulunamadi"

echo ""
echo "============================================"
echo -e "  ${GREEN}KURULUM TAMAMLANDI!${NC}"
echo "============================================"
echo ""
echo "  Baslatmak icin:"
echo "    source $VENV_DIR/bin/activate"
echo "    python3 src/main.py"
echo ""
echo "  veya servis olarak:"
echo "    sudo systemctl start lang-assistant"
echo ""
