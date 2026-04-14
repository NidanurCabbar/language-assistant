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
        """Piper modelleri kontrol et. Binary veya Python modu."""
        self._use_python = False

        # Binary kontrolü - yoksa Python piper-tts dene
        if not os.path.exists(self.binary_path):
            try:
                import piper
                self._use_python = True
                logger.info("Piper Python modu kullanilacak")
            except ImportError:
                logger.warning("Ne piper binary ne de piper-tts paketi bulunamadi")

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
            raw_audio = None

            if self._use_python:
                raw_audio = self._synth_python(text, model_path, config_path)
            else:
                raw_audio = self._synth_binary(text, model_path, config_path)

            if raw_audio is None:
                raw_audio = self._synth_onnx(text, model_path, config_path)

            if raw_audio is None:
                # Son fallback: espeak-ng (ozellikle Japonca icin)
                espeak_wav = self._synth_espeak(text, language)
                if espeak_wav is not None:
                    elapsed = time.time() - start
                    logger.info(
                        "TTS tamamlandi [espeak] (lang=%s, sure=%.2fs)",
                        language, elapsed,
                    )
                    return espeak_wav  # espeak zaten WAV uretir
                return None

            elapsed = time.time() - start
            logger.info(
                "TTS tamamlandi (lang=%s, sure=%.2fs, boyut=%dKB)",
                language, elapsed, len(raw_audio) // 1024,
            )
            return self._raw_to_wav(raw_audio)

        except Exception as e:
            logger.error("TTS hatasi: %s", e)
            return None

    def _synth_binary(self, text, model_path, config_path):
        """Piper binary ile sentez."""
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
                cmd, input=text.encode("utf-8"),
                capture_output=True, timeout=30,
            )
            if proc.returncode == 0:
                return proc.stdout
            logger.warning("Piper binary hatasi: %s", proc.stderr.decode()[:200])
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.warning("Piper binary kullanilamadi: %s", e)
        return None

    def _synth_python(self, text, model_path, config_path):
        """piper-tts Python paketi ile sentez."""
        try:
            from piper import PiperVoice
            voice = PiperVoice.load(model_path, config_path=config_path)
            import io, wave
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                voice.synthesize(text, wf)
            # WAV'dan raw PCM çıkar (header'ı atla)
            buf.seek(44)
            return buf.read()
        except Exception as e:
            logger.warning("Piper Python hatasi: %s", e)
        return None

    def _synth_onnx(self, text, model_path, config_path):
        """ONNX Runtime ile dogrudan sentez (son fallback)."""
        try:
            import json
            import numpy as np
            import onnxruntime as ort

            with open(config_path, "r") as f:
                cfg = json.load(f)

            # Basit karakter -> id mapping
            id_map = cfg.get("phoneme_id_map", {})
            phoneme_ids = [0]  # BOS
            for ch in text:
                if ch in id_map:
                    phoneme_ids.extend(id_map[ch])
                    phoneme_ids.append(0)  # pad
            phoneme_ids.append(0)  # EOS

            input_ids = np.array([phoneme_ids], dtype=np.int64)
            input_lengths = np.array([len(phoneme_ids)], dtype=np.int64)
            scales = np.array([0.667, self.length_scale, 0.8], dtype=np.float32)

            sess = ort.InferenceSession(model_path)
            result = sess.run(None, {
                "input": input_ids,
                "input_lengths": input_lengths,
                "scales": scales,
            })
            audio = result[0].squeeze()
            pcm = (audio * 32767).astype(np.int16)
            return pcm.tobytes()
        except Exception as e:
            logger.warning("ONNX fallback hatasi: %s", e)
        return None

    def _synth_espeak(self, text, language):
        """espeak-ng fallback (ozellikle Japonca/Korece icin)."""
        lang_map = {"ja": "ja", "ko": "ko", "en": "en", "tr": "tr"}
        espeak_lang = lang_map.get(language, "en")
        try:
            proc = subprocess.run(
                ["espeak-ng", "-v", espeak_lang, "-s", "130",
                 "--stdout", text],
                capture_output=True, timeout=15,
            )
            if proc.returncode == 0 and len(proc.stdout) > 44:
                logger.info("espeak-ng fallback kullanildi (lang=%s)", language)
                # espeak-ng dogrudan WAV uretir
                return proc.stdout
            logger.warning("espeak-ng bos cikti veya hata (lang=%s)", language)
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            logger.warning("espeak-ng kullanilamadi: %s", e)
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
