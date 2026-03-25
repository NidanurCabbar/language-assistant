#!/usr/bin/env python3
"""
Wake Word Veri Toplama Scripti
"Hey Friend" pozitif ve negatif ses örneklerini toplar.
RPi 5 mikrofonundan kayıt yapar, WAV dosyası olarak kaydeder.

Kullanim:
    python collect_wake_word_data.py --mode positive --count 100
    python collect_wake_word_data.py --mode negative --count 100
    python collect_wake_word_data.py --mode continuous --minutes 10
    python collect_wake_word_data.py --stats
"""
import argparse
import os
import sys
import wave
import time
import struct

# Proje kökü
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2
CHUNK = 1024

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
POSITIVE_DIR = os.path.join(DATA_DIR, "positive")
NEGATIVE_DIR = os.path.join(DATA_DIR, "negative")


def ensure_dirs():
    os.makedirs(POSITIVE_DIR, exist_ok=True)
    os.makedirs(NEGATIVE_DIR, exist_ok=True)


def record_sample(duration_s: float = 2.0) -> bytes:
    """Mikrofondan belirtilen süre kadar kayıt yap."""
    import pyaudio

    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=pyaudio.paInt16,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK,
    )

    frames = []
    num_chunks = int(RATE / CHUNK * duration_s)

    for _ in range(num_chunks):
        data = stream.read(CHUNK, exception_on_overflow=False)
        frames.append(data)

    stream.stop_stream()
    stream.close()
    pa.terminate()

    return b"".join(frames)


def save_wav(filepath: str, audio_data: bytes):
    """PCM verisini WAV dosyası olarak kaydet."""
    with wave.open(filepath, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(RATE)
        wf.writeframes(audio_data)


def collect_positive(count: int):
    """'Hey Friend' pozitif örneklerini topla."""
    ensure_dirs()
    existing = len([f for f in os.listdir(POSITIVE_DIR) if f.endswith(".wav")])

    print(f"\n{'='*50}")
    print(f"  POZITIF ORNEK TOPLAMA: 'Hey Friend'")
    print(f"  Mevcut: {existing} | Hedef: {existing + count}")
    print(f"{'='*50}\n")
    print("Her kayittan once 3-2-1 geri sayim yapilacak.")
    print("'Hey Friend' deyip 2 saniye bekleyin.\n")

    for i in range(count):
        idx = existing + i + 1
        input(f"[{idx}/{existing + count}] Enter'a bas ve 'Hey Friend' de...")

        # Geri sayım
        for n in [3, 2, 1]:
            print(f"  {n}...", end=" ", flush=True)
            time.sleep(0.5)
        print("KAYIT!", flush=True)

        audio = record_sample(duration_s=2.0)
        filepath = os.path.join(POSITIVE_DIR, f"hey_friend_{idx:04d}.wav")
        save_wav(filepath, audio)
        print(f"  -> Kaydedildi: {filepath}\n")

    print(f"\nToplam pozitif ornek: {existing + count}")


def collect_negative(count: int):
    """Negatif (arka plan / rastgele konuşma) örneklerini topla."""
    ensure_dirs()
    existing = len([f for f in os.listdir(NEGATIVE_DIR) if f.endswith(".wav")])

    print(f"\n{'='*50}")
    print(f"  NEGATIF ORNEK TOPLAMA")
    print(f"  Mevcut: {existing} | Hedef: {existing + count}")
    print(f"{'='*50}\n")
    print("'Hey Friend' DEMEDEN rastgele konusun veya sessiz kalin.")
    print("Her biri 2 saniye.\n")

    for i in range(count):
        idx = existing + i + 1
        input(f"[{idx}/{existing + count}] Enter'a bas (Hey Friend DEME!)...")

        print("  KAYIT...", flush=True)
        audio = record_sample(duration_s=2.0)
        filepath = os.path.join(NEGATIVE_DIR, f"negative_{idx:04d}.wav")
        save_wav(filepath, audio)
        print(f"  -> Kaydedildi: {filepath}\n")

    print(f"\nToplam negatif ornek: {existing + count}")


def collect_continuous(minutes: int):
    """Sürekli arka plan sesi kaydet (otomatik negatif veri)."""
    ensure_dirs()
    existing = len([f for f in os.listdir(NEGATIVE_DIR) if f.endswith(".wav")])

    total_samples = int(minutes * 60 / 2)  # Her biri 2 saniye

    print(f"\n{'='*50}")
    print(f"  SUREKLI KAYIT: {minutes} dakika")
    print(f"  Tahmini ornek sayisi: {total_samples}")
    print(f"{'='*50}\n")
    print("Kayit basliyor... Ctrl+C ile durdurun.\n")

    try:
        for i in range(total_samples):
            idx = existing + i + 1
            audio = record_sample(duration_s=2.0)
            filepath = os.path.join(NEGATIVE_DIR, f"bg_neg_{idx:04d}.wav")
            save_wav(filepath, audio)

            elapsed = (i + 1) * 2
            remaining = minutes * 60 - elapsed
            print(f"\r  Kayit {idx} | Gecen: {elapsed}s | Kalan: {remaining}s",
                  end="", flush=True)

    except KeyboardInterrupt:
        print(f"\n\nKayit durduruldu. {i + 1} ornek kaydedildi.")

    print(f"\nToplam negatif ornek: {existing + i + 1}")


def show_stats():
    """Toplanan veri istatistiklerini göster."""
    ensure_dirs()

    pos_count = len([f for f in os.listdir(POSITIVE_DIR) if f.endswith(".wav")])
    neg_count = len([f for f in os.listdir(NEGATIVE_DIR) if f.endswith(".wav")])
    syn_dir = os.path.join(DATA_DIR, "synthetic")
    syn_count = len([f for f in os.listdir(syn_dir) if f.endswith(".wav")]) if os.path.exists(syn_dir) else 0

    total = pos_count + neg_count + syn_count

    print(f"\n{'='*50}")
    print(f"  VERI ISTATISTIKLERI")
    print(f"{'='*50}")
    print(f"  Pozitif (Hey Friend): {pos_count:>5}")
    print(f"  Negatif (arka plan) : {neg_count:>5}")
    print(f"  Sentetik            : {syn_count:>5}")
    print(f"  {'─'*30}")
    print(f"  TOPLAM              : {total:>5}")
    print(f"{'='*50}")

    # Öneriler
    if pos_count < 50:
        print(f"\n  [!] En az 50 pozitif ornek onerilir (simdi: {pos_count})")
    if neg_count < 100:
        print(f"  [!] En az 100 negatif ornek onerilir (simdi: {neg_count})")
    if total >= 200:
        print(f"\n  [OK] Veri seti egitim icin yeterli gorunuyor!")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wake Word Veri Toplama")
    parser.add_argument("--mode", choices=["positive", "negative", "continuous", "stats"],
                        default="stats")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--minutes", type=int, default=10)

    args = parser.parse_args()

    if args.mode == "positive":
        collect_positive(args.count)
    elif args.mode == "negative":
        collect_negative(args.count)
    elif args.mode == "continuous":
        collect_continuous(args.minutes)
    else:
        show_stats()
