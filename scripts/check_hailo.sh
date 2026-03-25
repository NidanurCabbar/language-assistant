#!/bin/bash
# ============================================================
#  Hailo-8 AI HAT+ Donanım Kontrol Scripti
# ============================================================

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

pass() { echo -e "  ${GREEN}[PASS]${NC} $1"; }
fail() { echo -e "  ${RED}[FAIL]${NC} $1"; }
warn() { echo -e "  ${YELLOW}[WARN]${NC} $1"; }

echo "============================================"
echo "  Hailo-8 AI HAT+ Donanim Kontrolu"
echo "============================================"
echo ""

ERRORS=0

# 1. PCIe cihaz kontrolü
echo "1. PCIe Cihaz:"
if lspci 2>/dev/null | grep -qi "hailo"; then
    pass "Hailo PCIe cihazi algilandi"
    lspci | grep -i hailo | sed 's/^/     /'
else
    fail "Hailo PCIe cihazi bulunamadi"
    ((ERRORS++))
fi
echo ""

# 2. Kernel modülü
echo "2. Kernel Modulu:"
if lsmod | grep -q "hailo"; then
    pass "hailo kernel modulu yuklenmis"
else
    fail "hailo kernel modulu yuklu degil"
    warn "  Deneyin: sudo modprobe hailo_pci"
    ((ERRORS++))
fi
echo ""

# 3. Device node
echo "3. Device Node:"
if [ -e /dev/hailo0 ]; then
    pass "/dev/hailo0 mevcut"
    ls -la /dev/hailo0 | sed 's/^/     /'
else
    fail "/dev/hailo0 bulunamadi"
    ((ERRORS++))
fi
echo ""

# 4. HailoRT CLI
echo "4. HailoRT CLI:"
if command -v hailortcli &>/dev/null; then
    pass "hailortcli mevcut"
    hailortcli fw-control identify 2>/dev/null | sed 's/^/     /' || \
        warn "Firmware bilgisi alinamadi"
else
    fail "hailortcli kurulu degil"
    ((ERRORS++))
fi
echo ""

# 5. Python binding
echo "5. Python Hailo Binding:"
VENV="$(dirname "$0")/../.venv"
if [ -f "$VENV/bin/python3" ]; then
    PYBIN="$VENV/bin/python3"
else
    PYBIN="python3"
fi

$PYBIN -c "import hailo_platform; print('  OK:', hailo_platform.__version__)" 2>/dev/null && \
    pass "hailo_platform import basarili" || {
    warn "hailo_platform import edilemedi (NPU optimizasyonu devre disi)"
}
echo ""

# 6. Sıcaklık
echo "6. NPU Sicaklik:"
if command -v hailortcli &>/dev/null; then
    TEMP=$(hailortcli fw-control measure-temperature 2>/dev/null | grep -oP '\d+\.?\d*')
    if [ -n "$TEMP" ]; then
        pass "NPU sicaklik: ${TEMP}C"
    else
        warn "Sicaklik okunamadi"
    fi
else
    warn "hailortcli yok, sicaklik kontrol edilemedi"
fi
echo ""

# 7. Güç durumu
echo "7. Guc Durumu:"
if command -v hailortcli &>/dev/null; then
    hailortcli fw-control measure-power 2>/dev/null | sed 's/^/     /' || \
        warn "Guc bilgisi alinamadi"
else
    warn "hailortcli yok"
fi
echo ""

# Sonuç
echo "============================================"
if [ $ERRORS -eq 0 ]; then
    echo -e "  ${GREEN}TUM KONTROLLER BASARILI${NC}"
    echo "  Hailo-8 NPU kullanima hazir!"
else
    echo -e "  ${RED}$ERRORS HATA BULUNDU${NC}"
    echo "  NPU kullanilamaz, CPU fallback aktif olacak."
    echo ""
    echo "  Cozum onerisi:"
    echo "    sudo apt install hailo-all"
    echo "    sudo reboot"
fi
echo "============================================"
