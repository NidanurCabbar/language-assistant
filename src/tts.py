"""
TTS (Text-to-Speech) - Piper tabanlı.
Dile göre uygun ses modelini seçer, düşük gecikmeli ses üretir.
Japonca metin ön işleme (romaji/kana dönüşümü) dahil.
"""
import subprocess
import logging
import time
import os
from typing import Optional
from src.config_loader import get_config

logger = logging.getLogger(__name__)


class TextToSpeech:
    """Piper TTS motoru."""

    def __init__(self):
        cfg = get_config()["tts"]
        self.binary_path = cfg["binary_path"]
        self.models = cfg["models"]
        self.output_rate = cfg["output_sample_rate"]
        self.length_scale = cfg["length_scale"]
        self.speaker_id = cfg["speaker_id"]
        self._ja_preprocessor = None

    def initialize(self):
        """Piper binary'sini ve modelleri kontrol et."""
        # Binary kontrolü
        if not os.path.exists(self.binary_path):
            logger.warning("Piper binary bulunamadi: %s", self.binary_path)

        # Model dosyalarını kontrol et
        for lang, paths in self.models.items():
            model_path = paths["model"]
            if os.path.exists(model_path):
                logger.info("TTS model OK: %s -> %s", lang, model_path)
            else:
                logger.warning("TTS model eksik: %s -> %s", lang, model_path)

        # Japonca ön işlemci
        try:
            from pykakasi import kakasi
            self._ja_preprocessor = kakasi()
            logger.info("Japonca on islemci (pykakasi) hazir")
        except ImportError:
            logger.warning("pykakasi bulunamadi, Japonca TTS sinirli olacak")

    def synthesize(self, text: str, language: str) -> Optional[bytes]:
        """
        Metni sese dönüştür.
        Args:
            text: Seslendirilecek metin
            language: Dil kodu (en, tr, ko, ja)
        Returns:
            WAV formatında ses verisi (bytes) veya None
        """
        if language not in self.models:
            logger.warning("Dil icin TTS modeli yok: %s, 'en' kullaniliyor", language)
            language = "en"

        # Japonca metin ön işleme
        if language == "ja":
            text = self._preprocess_japanese(text)

        model_cfg = self.models[language]
        model_path = model_cfg["model"]
        config_path = model_cfg["config"]

        if not os.path.exists(model_path):
            logger.error("TTS model dosyasi bulunamadi: %s", model_path)
            return None

        start = time.time()

        try:
            cmd = [
                self.binary_path,
                "--model", model_path,
                "--config", config_path,
                "--output-raw",
                "--length-scale", str(self.length_scale),
                "--speaker", str(self.speaker_id),
            ]

            proc = subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                capture_output=True,
                timeout=30,
            )

            if proc.returncode != 0:
                logger.error("Piper hatasi: %s", proc.stderr.decode())
                return None

            raw_audio = proc.stdout
            elapsed = time.time() - start

            logger.info(
                "TTS tamamlandi (lang=%s, sure=%.2fs, boyut=%dKB)",
                language, elapsed, len(raw_audio) // 1024,
            )

            # Raw PCM -> WAV
            return self._raw_to_wav(raw_audio)

        except subprocess.TimeoutExpired:
            logger.error("Piper zaman asimi (30s)")
            return None
        except FileNotFoundError:
            logger.error("Piper binary bulunamadi: %s", self.binary_path)
            return None

    def _preprocess_japanese(self, text: str) -> str:
        """Japonca metin ön işleme - Kanji'yi okunabilir formata çevir."""
        if self._ja_preprocessor is None:
            return text

        try:
            result = self._ja_preprocessor.convert(text)
            # Hiragana versiyonunu kullan (TTS için en uygun)
            processed = ""
            for item in result:
                if item["orig"] != item["hira"]:
                    processed += item["hira"]
                else:
                    processed += item["orig"]
            return processed
        except Exception as e:
            logger.warning("Japonca on isleme hatasi: %s", e)
            return text

    def _raw_to_wav(self, raw_pcm: bytes) -> bytes:
        """Raw PCM verisini WAV formatına çevir."""
        import struct
        import io

        num_channels = 1
        sample_width = 2  # 16-bit
        byte_rate = self.output_rate * num_channels * sample_width
        block_align = num_channels * sample_width
        data_size = len(raw_pcm)

        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + data_size,
            b"WAVE",
            b"fmt ",
            16,
            1,  # PCM
            num_channels,
            self.output_rate,
            byte_rate,
            block_align,
            sample_width * 8,
            b"data",
            data_size,
        )

        return header + raw_pcm

    def speak_error(self, message: str):
        """Hata mesajını Türkçe seslendir."""
        wav = self.synthesize(message, "tr")
        if wav:
            from src.audio_utils import play_wav_bytes
            play_wav_bytes(wav)
