#!/usr/bin/env python3
"""
Cok Dilli Dil Ogrenme Asistani - Ana Dongü
Raspberry Pi 5 + Hailo-8 AI HAT+

Döngü:
  Wake Word -> VAD kayit -> Whisper STT -> Ollama LLM -> Piper TTS
"""
import sys
import os
import logging
import signal
import time
import numpy as np

# Proje kökünü Python path'e ekle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import load_config, get_config
from src.audio_utils import AudioStream, play_wav_bytes, audio_to_numpy
from src.wake_word import WakeWordDetector
from src.vad import VoiceActivityDetector
from src.stt import SpeechToText
from src.llm import LanguageModel
from src.tts import TextToSpeech


# --- Logging ---
def setup_logging():
    cfg = get_config()["system"]
    log_dir = os.path.dirname(cfg["log_file"])
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, cfg["log_level"]),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(cfg["log_file"], encoding="utf-8"),
        ],
    )

logger = logging.getLogger("main")


class LanguageAssistant:
    """Ana uygulama sınıfı."""

    def __init__(self):
        self.running = False
        self.wake_word = WakeWordDetector()
        self.vad = VoiceActivityDetector()
        self.stt = SpeechToText()
        self.llm = LanguageModel()
        self.tts = TextToSpeech()

    def initialize(self):
        """Tüm modülleri başlat."""
        logger.info("=" * 60)
        logger.info("Dil Ogrenme Asistani baslatiliyor...")
        logger.info("=" * 60)

        # RAM monitörü
        try:
            import psutil
            mem = psutil.virtual_memory()
            logger.info("RAM: %.0fMB / %.0fMB (%%%.0f kullaniliyor)",
                        mem.used / 1e6, mem.total / 1e6, mem.percent)
        except ImportError:
            pass

        steps = [
            ("Wake Word", self.wake_word.initialize),
            ("STT (Whisper)", self.stt.initialize),
            ("LLM (Ollama)", self.llm.initialize),
            ("TTS (Piper)", self.tts.initialize),
        ]

        for name, init_fn in steps:
            try:
                logger.info("[INIT] %s baslatiliyor...", name)
                init_fn()
                logger.info("[INIT] %s OK", name)
            except Exception as e:
                logger.error("[INIT] %s HATA: %s", name, e)
                self._speak_error(f"{name} baslatma hatasi. Sistem sinirli modda calisacak.")

        self.running = True
        logger.info("=" * 60)
        logger.info("Sistem hazir! 'Hey Friend' diyerek baslayabilirsin.")
        logger.info("=" * 60)

    def run(self):
        """Ana döngü."""
        cfg = get_config()["audio"]
        audio = AudioStream(
            rate=cfg["sample_rate"],
            chunk=cfg["chunk_size"],
            device_index=cfg.get("input_device"),
        )

        try:
            audio.open()
            logger.info("Mikrofon dinleniyor...")

            while self.running:
                try:
                    chunk = audio.read_chunk()
                    audio_np = np.frombuffer(chunk, dtype=np.int16)

                    # --- Adım 1: Wake Word algıla ---
                    if self.wake_word.detect(audio_np):
                        logger.info(">>> Wake word algilandi! Dinliyorum...")
                        self._play_activation_sound()
                        self._handle_conversation(audio)

                except KeyboardInterrupt:
                    break
                except Exception as e:
                    logger.error("Dongu hatasi: %s", e)
                    time.sleep(1)

        finally:
            audio.close()
            logger.info("Sistem kapatildi.")

    def _handle_conversation(self, audio: AudioStream):
        """Wake word sonrası konuşma döngüsü."""

        # --- Adım 2: VAD ile ses kaydet ---
        logger.info("VAD: Konusma bekleniyor...")
        speech_data = None
        timeout_start = time.time()

        while self.running:
            chunk = audio.read_chunk()
            result = self.vad.process_chunk(chunk)

            if result is not None:
                speech_data = result
                break

            # 10 saniye sessizlik -> geri dön
            if time.time() - timeout_start > 10:
                logger.info("VAD: 10s sessizlik, beklemeye donuluyor")
                return

        if speech_data is None or len(speech_data) < 1600:
            return

        # --- Adım 3: STT (Whisper) ---
        try:
            text, detected_lang, confidence = self.stt.transcribe(speech_data)
        except Exception as e:
            logger.error("STT hatasi: %s", e)
            self._speak_error("Konusmanizi anlayamadim, tekrar deneyin.")
            return

        if not text or len(text.strip()) < 2:
            logger.info("STT: Bos metin, iptal")
            return

        logger.info("Kullanici: '%s' (dil=%s)", text, detected_lang)

        # --- Adım 4: LLM ---
        try:
            reply = self.llm.chat(text)
        except Exception as e:
            logger.error("LLM hatasi: %s", e)
            self._speak_error("Yanitlayamiyorum, Ollama baglantisini kontrol edin.")
            return

        logger.info("Asistan: '%s'", reply[:100])

        # --- Adım 5: TTS ---
        target_lang = self.llm.get_current_language()
        try:
            wav_data = self.tts.synthesize(reply, target_lang)
            if wav_data:
                play_wav_bytes(wav_data)
        except Exception as e:
            logger.error("TTS hatasi: %s", e)

    def _play_activation_sound(self):
        """Wake word algılandığında kısa bir 'bip' çal."""
        try:
            # Basit sinüs dalga bip sesi
            duration = 0.15
            freq = 880
            rate = 16000
            t = np.linspace(0, duration, int(rate * duration), False)
            tone = (np.sin(2 * np.pi * freq * t) * 8000).astype(np.int16)
            from src.audio_utils import numpy_to_wav_bytes
            wav = numpy_to_wav_bytes(tone.astype(np.float32) / 32768.0, rate)
            play_wav_bytes(wav)
        except Exception:
            pass  # Bip çalamazsa sessizce devam et

    def _speak_error(self, message: str):
        """Hata mesajını sesli uyarı olarak çal."""
        try:
            self.tts.speak_error(message)
        except Exception:
            logger.error("Sesli hata uyarisi da basarisiz: %s", message)

    def shutdown(self):
        """Sistemi kapat."""
        self.running = False
        logger.info("Kapatma sinyali alindi...")


def main():
    config = load_config()
    setup_logging()

    assistant = LanguageAssistant()

    # Graceful shutdown
    def signal_handler(sig, frame):
        assistant.shutdown()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    assistant.initialize()
    assistant.run()


if __name__ == "__main__":
    main()
