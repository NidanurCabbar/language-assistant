#!/usr/bin/env python3
"""
Sentetik Wake Word Verisi Üretici
Piper TTS + ses augmentasyonu ile "Hey Friend" sentetik örnekler üretir.
Farklı hız, pitch ve arka plan gürültüsü varyasyonları ekler.

Kullanim:
    python generate_synthetic_data.py --count 500
"""
import argparse
import os
import sys
import subprocess
import random
import struct
import wave
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

RATE = 16000
SYNTHETIC_DIR = os.path.join(PROJECT_ROOT, "data", "synthetic")
PIPER_BIN = "/usr/local/bin/piper"
PIPER_MODEL = os.path.join(PROJECT_ROOT, "models", "piper", "en",
                            "en_US-lessac-medium.onnx")
PIPER_CONFIG = PIPER_MODEL + ".json"


def generate_base_tts(text: str, output_path: str, length_scale: float = 1.0):
    """Piper ile temel ses üret."""
    cmd = [
        PIPER_BIN,
        "--model", PIPER_MODEL,
        "--config", PIPER_CONFIG,
        "--output_file", output_path,
        "--length-scale", str(length_scale),
    ]
    proc = subprocess.run(
        cmd,
        input=text.encode("utf-8"),
        capture_output=True,
        timeout=10,
    )
    return proc.returncode == 0


def read_wav(filepath: str) -> np.ndarray:
    """WAV dosyasını numpy array olarak oku."""
    with wave.open(filepath, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    return audio


def write_wav(filepath: str, audio: np.ndarray, rate: int = RATE):
    """Numpy array'i WAV dosyası olarak kaydet."""
    audio_int16 = np.clip(audio, -32768, 32767).astype(np.int16)
    with wave.open(filepath, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(audio_int16.tobytes())


def add_noise(audio: np.ndarray, snr_db: float = 20.0) -> np.ndarray:
    """Gaussian gürültü ekle."""
    signal_power = np.mean(audio ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), len(audio))
    return audio + noise.astype(np.float32)


def change_pitch(audio: np.ndarray, semitones: float) -> np.ndarray:
    """Basit pitch değiştirme (resampling ile)."""
    factor = 2 ** (semitones / 12.0)
    indices = np.round(np.arange(0, len(audio), factor)).astype(int)
    indices = indices[indices < len(audio)]
    return audio[indices]


def add_reverb(audio: np.ndarray, decay: float = 0.3) -> np.ndarray:
    """Basit reverb efekti."""
    delay_samples = int(RATE * 0.05)  # 50ms gecikme
    reverb = np.zeros(len(audio) + delay_samples)
    reverb[:len(audio)] += audio
    reverb[delay_samples:delay_samples + len(audio)] += audio * decay
    return reverb[:len(audio)]


def pad_or_trim(audio: np.ndarray, target_length: int) -> np.ndarray:
    """Ses verisini hedef uzunluğa getir."""
    if len(audio) > target_length:
        # Rastgele bir yerden kes
        start = random.randint(0, len(audio) - target_length)
        return audio[start:start + target_length]
    elif len(audio) < target_length:
        # Sıfırlarla doldur
        pad_before = random.randint(0, target_length - len(audio))
        padded = np.zeros(target_length, dtype=np.float32)
        padded[pad_before:pad_before + len(audio)] = audio
        return padded
    return audio


def generate_augmented_samples(count: int):
    """Augmentasyon ile sentetik veri üret."""
    os.makedirs(SYNTHETIC_DIR, exist_ok=True)

    # Varyasyon cümleleri
    phrases = ["Hey Friend", "hey friend", "Hey friend", "hey Friend"]

    # Hız varyasyonları
    speed_variants = [0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15]

    target_samples = RATE * 2  # 2 saniyelik çıktı
    generated = 0
    existing = len([f for f in os.listdir(SYNTHETIC_DIR) if f.endswith(".wav")])

    print(f"\nSentetik veri uretimi basliyor... (hedef: {count})")
    print(f"Mevcut: {existing}\n")

    tmp_wav = os.path.join(SYNTHETIC_DIR, "_tmp.wav")

    for i in range(count):
        idx = existing + i + 1
        phrase = random.choice(phrases)
        speed = random.choice(speed_variants)

        # 1. TTS ile temel ses üret
        if not generate_base_tts(phrase, tmp_wav, length_scale=speed):
            print(f"  [{idx}] TTS basarisiz, atlaniyor")
            continue

        audio = read_wav(tmp_wav)

        # 2. Rastgele augmentasyonlar uygula
        augmentations = []

        # Gürültü ekleme (%70 ihtimal)
        if random.random() < 0.7:
            snr = random.uniform(10, 30)
            audio = add_noise(audio, snr)
            augmentations.append(f"noise(snr={snr:.0f})")

        # Pitch değiştirme (%50 ihtimal)
        if random.random() < 0.5:
            semitones = random.uniform(-2, 2)
            audio = change_pitch(audio, semitones)
            augmentations.append(f"pitch({semitones:+.1f})")

        # Reverb (%30 ihtimal)
        if random.random() < 0.3:
            decay = random.uniform(0.1, 0.4)
            audio = add_reverb(audio, decay)
            augmentations.append(f"reverb({decay:.1f})")

        # Ses seviyesi değişimi
        volume = random.uniform(0.5, 1.5)
        audio = audio * volume
        augmentations.append(f"vol({volume:.1f})")

        # 3. 2 saniyeye normalize et
        audio = pad_or_trim(audio, target_samples)

        # 4. Kaydet
        outpath = os.path.join(SYNTHETIC_DIR, f"syn_hey_friend_{idx:04d}.wav")
        write_wav(outpath, audio)
        generated += 1

        aug_str = ", ".join(augmentations) if augmentations else "clean"
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  [{idx}] speed={speed:.2f} | {aug_str}")

    # Temizlik
    if os.path.exists(tmp_wav):
        os.remove(tmp_wav)

    print(f"\n  Uretilen: {generated}")
    print(f"  Toplam sentetik: {existing + generated}")
    print(f"  Konum: {SYNTHETIC_DIR}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sentetik Wake Word Verisi")
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()

    generate_augmented_samples(args.count)
