"""
Wake Word algılama - openWakeWord tabanlı.
"Hey Friend" tetikleyici kelimesi ile sistemi uyandırır.
Özel eğitilmiş model veya varsayılan model kullanabilir.
"""
import logging
import numpy as np
from typing import Optional
from src.config_loader import get_config

logger = logging.getLogger(__name__)


class WakeWordDetector:
    """openWakeWord ile wake word algılama."""

    def __init__(self):
        cfg = get_config()["wake_word"]
        self.threshold = cfg["threshold"]
        self.cooldown_s = cfg["cooldown_seconds"]
        self.model_path = cfg["model_path"]
        self._model = None
        self._last_trigger_time = 0

    def initialize(self):
        """Modeli yükle."""
        import openwakeword
        from openwakeword.model import Model
        import os

        if os.path.exists(self.model_path):
            logger.info("Ozel wake word modeli yukleniyor: %s", self.model_path)
            self._model = Model(
                wakeword_models=[self.model_path],
                inference_framework="tflite",
            )
        else:
            logger.warning(
                "Ozel model bulunamadi (%s), varsayilan 'hey_jarvis' kullanilacak",
                self.model_path,
            )
            self._model = Model(
                wakeword_models=["hey_jarvis"],
                inference_framework="tflite",
            )
        logger.info("Wake word modeli hazir (threshold=%.2f)", self.threshold)

    def detect(self, audio_chunk: np.ndarray) -> bool:
        """
        Ses chunk'ında wake word var mı kontrol et.
        Args:
            audio_chunk: int16 numpy array (16kHz mono)
        Returns:
            True ise wake word algılandı.
        """
        import time

        if self._model is None:
            raise RuntimeError("Model yuklenmemis, once initialize() cagirin")

        now = time.time()
        if now - self._last_trigger_time < self.cooldown_s:
            return False

        prediction = self._model.predict(audio_chunk)

        for model_name, scores in self._model.prediction_buffer.items():
            current_score = scores[-1] if len(scores) > 0 else 0
            if current_score >= self.threshold:
                logger.info(
                    "Wake word algilandi! (model=%s, score=%.3f)",
                    model_name, current_score,
                )
                self._last_trigger_time = now
                self._model.reset()
                return True

        return False

    def reset(self):
        """Prediction buffer'ı sıfırla."""
        if self._model:
            self._model.reset()
