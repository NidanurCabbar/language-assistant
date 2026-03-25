"""
VAD (Voice Activity Detection) - WebRTC tabanlı.
Eller serbest kullanım için: konuşma başlayınca kayıt, bitince dur.
"""
import webrtcvad
import collections
import logging
from typing import Optional
from src.config_loader import get_config

logger = logging.getLogger(__name__)


class VoiceActivityDetector:
    """WebRTC VAD ile konuşma algılama."""

    def __init__(self):
        cfg = get_config()["vad"]
        self.sample_rate = cfg["sample_rate"]
        self.frame_duration_ms = cfg["frame_duration_ms"]
        self.silence_timeout_ms = cfg["silence_timeout_ms"]
        self.min_speech_ms = cfg["min_speech_duration_ms"]
        self.max_speech_s = cfg["max_speech_duration_s"]

        self.vad = webrtcvad.Vad(cfg["aggressiveness"])
        self.frame_bytes = int(self.sample_rate * self.frame_duration_ms / 1000) * 2
        self._reset()
        logger.info("VAD baslatildi (aggressiveness=%d)", cfg["aggressiveness"])

    def _reset(self):
        """Dahili durumu sıfırla."""
        self._speech_frames = []
        self._silence_count = 0
        self._speech_started = False
        self._total_speech_ms = 0

    def process_chunk(self, audio_chunk: bytes) -> Optional[bytes]:
        """
        Ses chunk'ı işle.
        Returns:
            None: Henüz konuşma tamamlanmadı, daha fazla veri bekle.
            bytes: Konuşma tamamlandı, tüm ses verisini döndür.
        """
        frames = self._split_to_frames(audio_chunk)

        for frame in frames:
            if len(frame) != self.frame_bytes:
                continue

            is_speech = self.vad.is_speech(frame, self.sample_rate)

            if is_speech:
                if not self._speech_started:
                    self._speech_started = True
                    logger.debug("Konusma basladi")
                self._speech_frames.append(frame)
                self._silence_count = 0
                self._total_speech_ms += self.frame_duration_ms
            elif self._speech_started:
                self._speech_frames.append(frame)
                self._silence_count += self.frame_duration_ms

            # Maksimum süre aşıldı mı?
            if self._total_speech_ms >= self.max_speech_s * 1000:
                logger.info("Maks konusma suresi asildi (%ds)", self.max_speech_s)
                return self._finalize()

            # Sessizlik timeout'u aşıldı mı?
            if (self._speech_started and
                    self._silence_count >= self.silence_timeout_ms):
                total_ms = self._total_speech_ms
                if total_ms >= self.min_speech_ms:
                    logger.info("Konusma bitti (sure=%dms)", total_ms)
                    return self._finalize()
                else:
                    logger.debug("Konusma cok kisa (%dms), iptal", total_ms)
                    self._reset()

        return None

    def _finalize(self) -> bytes:
        """Biriken ses verilerini birleştir ve döndür."""
        result = b"".join(self._speech_frames)
        self._reset()
        return result

    def _split_to_frames(self, audio_chunk: bytes) -> list:
        """Ses verisini VAD frame'lerine böl."""
        frames = []
        offset = 0
        while offset + self.frame_bytes <= len(audio_chunk):
            frames.append(audio_chunk[offset:offset + self.frame_bytes])
            offset += self.frame_bytes
        return frames

    def force_stop(self) -> Optional[bytes]:
        """Kaydı zorla durdur ve biriken veriyi döndür."""
        if self._speech_started and self._speech_frames:
            return self._finalize()
        self._reset()
        return None
