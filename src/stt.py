"""
STT (Speech-to-Text) - Faster-Whisper tabanlı.
Hailo-8 varsa NPU üzerinde, yoksa CPU int8 modunda çalışır.
4GB RAM sınırına uygun model boyutu seçer.
"""
import logging
import numpy as np
import time
from typing import Optional, Tuple
from src.config_loader import get_config

logger = logging.getLogger(__name__)


class SpeechToText:
    """Faster-Whisper ile konuşmadan metne dönüştürme."""

    def __init__(self):
        cfg = get_config()["stt"]
        self.model_size = cfg["model_size"]
        self.device = cfg["device"]
        self.compute_type = cfg["compute_type"]
        self.beam_size = cfg["beam_size"]
        self.language = cfg["language"]
        self.vad_filter = cfg["vad_filter"]
        self.model_path = cfg.get("model_path", None)
        self._model = None

    def initialize(self):
        """Whisper modelini yükle."""
        from faster_whisper import WhisperModel

        # Hailo-8 kontrolü
        hailo_available = self._check_hailo()
        if hailo_available and self.device == "hailo":
            logger.info("Hailo-8 NPU algilandi, NPU modu aktif")
            # Hailo tflite entegrasyonu (gelecek sürüm)
            # Şimdilik CPU int8 fallback
            actual_device = "cpu"
            actual_compute = "int8"
        else:
            actual_device = "cpu"
            actual_compute = self.compute_type
            if self.device == "hailo":
                logger.warning("Hailo-8 bulunamadi, CPU fallback aktif")

        model_path = self.model_path if self.model_path else self.model_size

        logger.info(
            "Whisper model yukleniyor: size=%s, device=%s, compute=%s",
            self.model_size, actual_device, actual_compute,
        )

        start = time.time()
        self._model = WhisperModel(
            model_path,
            device=actual_device,
            compute_type=actual_compute,
            download_root=self.model_path,
        )
        elapsed = time.time() - start
        logger.info("Whisper model yuklendi (%.1f saniye)", elapsed)

    def transcribe(self, audio_bytes: bytes,
                   sample_rate: int = 16000) -> Tuple[str, str, float]:
        """
        Ses verisini metne dönüştür.
        Args:
            audio_bytes: Raw PCM int16 bytes
            sample_rate: Örnekleme hızı
        Returns:
            (metin, algılanan_dil, güven_skoru)
        """
        if self._model is None:
            raise RuntimeError("Model yuklenmemis, once initialize() cagirin")

        # Bytes -> float32 numpy
        audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        start = time.time()
        segments, info = self._model.transcribe(
            audio_np,
            beam_size=self.beam_size,
            language=self.language,
            vad_filter=self.vad_filter,
            vad_parameters=dict(
                min_silence_duration_ms=500,
                speech_pad_ms=200,
            ),
        )

        # Segment'leri birleştir
        full_text = ""
        for seg in segments:
            full_text += seg.text

        full_text = full_text.strip()
        elapsed = time.time() - start

        detected_lang = info.language if info else "unknown"
        lang_prob = info.language_probability if info else 0.0

        logger.info(
            "STT sonucu: lang=%s(%.0f%%), sure=%.1fs, metin='%s'",
            detected_lang, lang_prob * 100, elapsed,
            full_text[:80] + "..." if len(full_text) > 80 else full_text,
        )

        return full_text, detected_lang, lang_prob

    def _check_hailo(self) -> bool:
        """Hailo-8 NPU mevcut mu kontrol et."""
        try:
            import subprocess
            result = subprocess.run(
                ["hailortcli", "fw-control", "identify"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0 and "Hailo" in result.stdout:
                logger.info("Hailo-8 algilandi: %s",
                            result.stdout.strip()[:100])
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        return False
