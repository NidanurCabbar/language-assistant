#!/usr/bin/env python3
"""
Wake Word Model Degerlendirme & Threshold Bulma
Egitilmis modeli test verileriyle degerlendirir.
Optimal threshold degerini otomatik bulur.

Kullanim:
    python evaluate_wake_word.py --find-threshold
    python evaluate_wake_word.py --live --threshold 0.6
"""
import argparse
import os
import sys
import glob
import wave
import time
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

RATE = 16000
TARGET_LENGTH = 2 * RATE
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "wake_word",
                           "hey_friend_quantized.tflite")


def load_tflite_model(model_path: str):
    """TFLite modelini yükle."""
    try:
        import tflite_runtime.interpreter as tflite
    except ImportError:
        import tensorflow.lite as tflite

    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


def predict_tflite(interpreter, mel_features: np.ndarray) -> float:
    """TFLite modeli ile tahmin yap."""
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Input hazırla
    input_data = mel_features.astype(np.float32)
    if len(input_data.shape) == 2:
        input_data = input_data[np.newaxis, ..., np.newaxis]
    elif len(input_data.shape) == 3:
        input_data = input_data[np.newaxis, ...]

    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]["index"])
    return float(output[0][0])


def load_wav(filepath: str) -> np.ndarray:
    """WAV dosyasını yükle."""
    with wave.open(filepath, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

    if len(audio) > TARGET_LENGTH:
        start = (len(audio) - TARGET_LENGTH) // 2
        audio = audio[start:start + TARGET_LENGTH]
    elif len(audio) < TARGET_LENGTH:
        pad = TARGET_LENGTH - len(audio)
        audio = np.pad(audio, (pad // 2, pad - pad // 2))

    return audio


def compute_mel(audio: np.ndarray) -> np.ndarray:
    """Mel spektrogram hesapla."""
    try:
        import librosa
        mel = librosa.feature.melspectrogram(
            y=audio, sr=RATE, n_mels=32,
            hop_length=160, win_length=400, n_fft=512,
        )
        return librosa.power_to_db(mel, ref=np.max).T
    except ImportError:
        # Basit fallback
        from scripts.train_wake_word import _simple_mel
        return _simple_mel(audio)


def find_optimal_threshold():
    """Test verileriyle optimal threshold bul."""
    data_dir = os.path.join(PROJECT_ROOT, "data")
    test_pos_dir = os.path.join(data_dir, "test_positive")
    test_neg_dir = os.path.join(data_dir, "test_negative")

    # Test verisi yoksa eğitim verisinin %20'sini kullan
    pos_files = glob.glob(os.path.join(test_pos_dir, "*.wav"))
    neg_files = glob.glob(os.path.join(test_neg_dir, "*.wav"))

    if not pos_files:
        print("  Test pozitif verisi yok, egitim verisinden ayriliyor...")
        all_pos = glob.glob(os.path.join(data_dir, "positive", "*.wav"))
        split = max(1, len(all_pos) // 5)
        pos_files = all_pos[-split:]

    if not neg_files:
        print("  Test negatif verisi yok, egitim verisinden ayriliyor...")
        all_neg = glob.glob(os.path.join(data_dir, "negative", "*.wav"))
        split = max(1, len(all_neg) // 5)
        neg_files = all_neg[-split:]

    if not pos_files or not neg_files:
        print("\n[HATA] Yeterli test verisi yok!")
        print("  Once veri toplayin.")
        return

    print(f"\n  Test pozitif: {len(pos_files)}")
    print(f"  Test negatif: {len(neg_files)}")

    # Model yükle
    print(f"\n  Model yukleniyor: {MODEL_PATH}")
    interpreter = load_tflite_model(MODEL_PATH)

    # Tahminler
    pos_scores = []
    neg_scores = []

    print("\n  Pozitif ornekler degerlendiriliyor...")
    for f in pos_files:
        audio = load_wav(f)
        mel = compute_mel(audio)
        score = predict_tflite(interpreter, mel)
        pos_scores.append(score)

    print("  Negatif ornekler degerlendiriliyor...")
    for f in neg_files:
        audio = load_wav(f)
        mel = compute_mel(audio)
        score = predict_tflite(interpreter, mel)
        neg_scores.append(score)

    pos_scores = np.array(pos_scores)
    neg_scores = np.array(neg_scores)

    # Optimal threshold araması
    print(f"\n{'='*60}")
    print(f"  THRESHOLD ANALIZI")
    print(f"{'='*60}")
    print(f"  {'Threshold':>10} | {'TPR':>6} | {'FPR':>6} | {'F1':>6} | Durum")
    print(f"  {'-'*50}")

    best_f1 = 0
    best_threshold = 0.5

    for thresh in np.arange(0.3, 0.95, 0.05):
        tp = np.sum(pos_scores >= thresh)
        fn = np.sum(pos_scores < thresh)
        fp = np.sum(neg_scores >= thresh)
        tn = np.sum(neg_scores < thresh)

        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tpr
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        marker = ""
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh
            marker = " <-- EN IYI"

        print(f"  {thresh:>10.2f} | {tpr:>5.1%} | {fpr:>5.1%} | {f1:>5.3f} |{marker}")

    print(f"\n  OPTIMAL THRESHOLD: {best_threshold:.2f} (F1={best_f1:.3f})")
    print(f"\n  config/config.yaml -> wake_word.threshold: {best_threshold:.2f}")
    print(f"{'='*60}")

    # Detaylı istatistikler
    print(f"\n  Pozitif skorlar: min={pos_scores.min():.3f} max={pos_scores.max():.3f} ort={pos_scores.mean():.3f}")
    print(f"  Negatif skorlar: min={neg_scores.min():.3f} max={neg_scores.max():.3f} ort={neg_scores.mean():.3f}")


def live_test(threshold: float):
    """Canlı mikrofon testi."""
    import pyaudio

    print(f"\n{'='*50}")
    print(f"  CANLI WAKE WORD TESTI")
    print(f"  Threshold: {threshold}")
    print(f"  Cikmak icin Ctrl+C")
    print(f"{'='*50}\n")

    interpreter = load_tflite_model(MODEL_PATH)

    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=RATE,
        input=True,
        frames_per_buffer=1024,
    )

    buffer = np.zeros(TARGET_LENGTH, dtype=np.float32)
    chunk_samples = 1024

    print("Dinleniyor... 'Hey Friend' deyin!\n")

    try:
        while True:
            data = stream.read(1024, exception_on_overflow=False)
            chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

            # Sliding window
            buffer = np.roll(buffer, -len(chunk))
            buffer[-len(chunk):] = chunk

            # Her 0.5 saniyede bir tahmin yap
            mel = compute_mel(buffer)
            score = predict_tflite(interpreter, mel)

            bar = "#" * int(score * 40)
            status = "ALGILANDI!" if score >= threshold else ""
            print(f"\r  Skor: {score:.3f} [{bar:<40}] {status}", end="", flush=True)

            if score >= threshold:
                print(f"\n  >>> 'Hey Friend' algilandi! (skor={score:.3f})")
                time.sleep(1)  # Cooldown

    except KeyboardInterrupt:
        print("\n\nTest sonlandirildi.")
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wake Word Degerlendirme")
    parser.add_argument("--find-threshold", action="store_true",
                        help="Optimal threshold degerini bul")
    parser.add_argument("--live", action="store_true",
                        help="Canli mikrofon testi")
    parser.add_argument("--threshold", type=float, default=0.6,
                        help="Canli test icin threshold (default: 0.6)")
    args = parser.parse_args()

    if args.find_threshold:
        find_optimal_threshold()
    elif args.live:
        live_test(args.threshold)
    else:
        parser.print_help()
