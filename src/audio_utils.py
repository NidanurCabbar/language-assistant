"""
Ses I/O yardımcıları - mikrofon okuma, hoparlör çıkışı.
Raspberry Pi 5 USB/I2S mikrofon ve hoparlör ile çalışır.
"""
import pyaudio
import wave
import io
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)

# --- Sabitler ---
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 1024


class AudioStream:
    """Mikrofon akışını yönetir."""

    def __init__(self, rate: int = RATE, chunk: int = CHUNK,
                 device_index: Optional[int] = None):
        self.rate = rate
        self.chunk = chunk
        self.device_index = device_index
        self._pa: Optional[pyaudio.PyAudio] = None
        self._stream = None

    def open(self):
        """Mikrofon akışını başlat."""
        self._pa = pyaudio.PyAudio()

        if self.device_index is None:
            self.device_index = self._find_input_device()

        self._stream = self._pa.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=self.rate,
            input=True,
            input_device_index=self.device_index,
            frames_per_buffer=self.chunk,
        )
        logger.info("Mikrofon acildi (device=%s, rate=%d)",
                     self.device_index, self.rate)

    def read_chunk(self) -> bytes:
        """Bir chunk ses verisi oku."""
        if self._stream is None:
            raise RuntimeError("Stream acilmamis, once open() cagirin")
        return self._stream.read(self.chunk, exception_on_overflow=False)

    def close(self):
        """Akışı kapat."""
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        if self._pa:
            self._pa.terminate()
        logger.info("Mikrofon kapatildi")

    def _find_input_device(self) -> Optional[int]:
        """Kullanılabilir ilk giriş cihazını bul."""
        for i in range(self._pa.get_device_count()):
            info = self._pa.get_device_info_by_index(i)
            if info["maxInputChannels"] > 0:
                logger.debug("Giris cihazi bulundu: %s (index=%d)",
                             info["name"], i)
                return i
        logger.warning("Giris cihazi bulunamadi, varsayilan kullanilacak")
        return None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *args):
        self.close()


def play_wav_bytes(wav_data: bytes, device_index: Optional[int] = None):
    """WAV formatındaki ses verisini hoparlörden çal. PipeWire/PyAudio fallback."""
    # Önce pw-play dene (PipeWire - Bluetooth için en güvenilir)
    try:
        import tempfile, subprocess, os
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(wav_data)
            tmp_path = f.name
        subprocess.run(["pw-play", tmp_path], timeout=30, check=True,
                       capture_output=True)
        os.unlink(tmp_path)
        return
    except (FileNotFoundError, subprocess.SubprocessError):
        logger.debug("pw-play basarisiz, PyAudio deneniyor")

    # PyAudio fallback
    pa = pyaudio.PyAudio()
    try:
        wf = wave.open(io.BytesIO(wav_data), "rb")
        stream = pa.open(
            format=pa.get_format_from_width(wf.getsampwidth()),
            channels=wf.getnchannels(),
            rate=wf.getframerate(),
            output=True,
            output_device_index=device_index,
        )
        data = wf.readframes(CHUNK)
        while data:
            stream.write(data)
            data = wf.readframes(CHUNK)
        stream.stop_stream()
        stream.close()
    finally:
        pa.terminate()


def audio_to_numpy(audio_bytes: bytes) -> np.ndarray:
    """Raw PCM bytes -> numpy float32 array."""
    audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
    return audio_np.astype(np.float32) / 32768.0


def numpy_to_wav_bytes(audio_np: np.ndarray, rate: int = RATE) -> bytes:
    """Numpy array -> WAV bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        pcm = (audio_np * 32767).astype(np.int16)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()
