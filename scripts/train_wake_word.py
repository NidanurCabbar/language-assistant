#!/usr/bin/env python3
"""
Wake Word Model Egitici
openWakeWord formatında "Hey Friend" modeli eğitir.
Toplanan pozitif + sentetik + negatif verilerden .tflite model üretir.

Kullanim:
    python train_wake_word.py --epochs 150 --batch-size 32
"""
import argparse
import os
import sys
import glob
import wave
import random
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

RATE = 16000
N_MELS = 32
HOP_LENGTH = 160
WIN_LENGTH = 400
N_FFT = 512
TARGET_LENGTH = 2 * RATE  # 2 saniye


def load_wav(filepath: str) -> np.ndarray:
    """WAV dosyasını yükle ve normalize et."""
    with wave.open(filepath, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

    # 2 saniyeye normalize
    if len(audio) > TARGET_LENGTH:
        start = (len(audio) - TARGET_LENGTH) // 2
        audio = audio[start:start + TARGET_LENGTH]
    elif len(audio) < TARGET_LENGTH:
        pad_total = TARGET_LENGTH - len(audio)
        pad_before = pad_total // 2
        audio = np.pad(audio, (pad_before, pad_total - pad_before))

    return audio


def compute_mel_spectrogram(audio: np.ndarray) -> np.ndarray:
    """Mel spektrogram hesapla (librosa benzeri, hafif)."""
    try:
        import librosa
        mel = librosa.feature.melspectrogram(
            y=audio, sr=RATE, n_mels=N_MELS,
            hop_length=HOP_LENGTH, win_length=WIN_LENGTH, n_fft=N_FFT,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        return mel_db.T  # (time, n_mels)
    except ImportError:
        # Fallback: basit FFT tabanlı
        return _simple_mel(audio)


def _simple_mel(audio: np.ndarray) -> np.ndarray:
    """librosa olmadan basit mel benzeri öznitelik çıkarımı."""
    num_frames = (len(audio) - WIN_LENGTH) // HOP_LENGTH + 1
    features = np.zeros((num_frames, N_MELS), dtype=np.float32)

    for i in range(num_frames):
        start = i * HOP_LENGTH
        frame = audio[start:start + WIN_LENGTH]
        windowed = frame * np.hanning(WIN_LENGTH)
        fft = np.abs(np.fft.rfft(windowed, n=N_FFT))
        # Basit mel binning
        bin_size = len(fft) // N_MELS
        for j in range(N_MELS):
            features[i, j] = np.mean(fft[j * bin_size:(j + 1) * bin_size])

    # Log scale
    features = np.log(features + 1e-8)
    return features


def load_dataset(data_dir: str):
    """Veri setini yükle."""
    positive_dir = os.path.join(data_dir, "positive")
    negative_dir = os.path.join(data_dir, "negative")
    synthetic_dir = os.path.join(data_dir, "synthetic")

    X, y = [], []

    # Pozitif örnekler
    pos_files = glob.glob(os.path.join(positive_dir, "*.wav"))
    print(f"  Pozitif ornekler: {len(pos_files)}")
    for f in pos_files:
        try:
            audio = load_wav(f)
            mel = compute_mel_spectrogram(audio)
            X.append(mel)
            y.append(1)
        except Exception as e:
            print(f"  [!] Hata: {f}: {e}")

    # Sentetik örnekler
    syn_files = glob.glob(os.path.join(synthetic_dir, "*.wav"))
    print(f"  Sentetik ornekler: {len(syn_files)}")
    for f in syn_files:
        try:
            audio = load_wav(f)
            mel = compute_mel_spectrogram(audio)
            X.append(mel)
            y.append(1)
        except Exception as e:
            print(f"  [!] Hata: {f}: {e}")

    # Negatif örnekler
    neg_files = glob.glob(os.path.join(negative_dir, "*.wav"))
    print(f"  Negatif ornekler: {len(neg_files)}")
    for f in neg_files:
        try:
            audio = load_wav(f)
            mel = compute_mel_spectrogram(audio)
            X.append(mel)
            y.append(0)
        except Exception as e:
            print(f"  [!] Hata: {f}: {e}")

    return np.array(X), np.array(y)


def build_model(input_shape):
    """Hafif CNN modeli oluştur (RPi 5 + tflite optimize)."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential([
        layers.Input(shape=input_shape),

        # Block 1
        layers.Conv2D(16, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),

        # Block 2
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 3
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.4),

        # Classifier
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


def convert_to_tflite(model, output_path: str):
    """Modeli quantized tflite formatına dönüştür."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

    # Full integer quantization (Hailo-8 uyumlu)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]

    tflite_model = converter.convert()

    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_kb = len(tflite_model) / 1024
    print(f"\n  Model kaydedildi: {output_path}")
    print(f"  Boyut: {size_kb:.1f} KB")

    return output_path


def train(epochs: int, batch_size: int):
    """Eğitim pipeline'ı."""
    import tensorflow as tf

    data_dir = os.path.join(PROJECT_ROOT, "data")
    model_dir = os.path.join(PROJECT_ROOT, "models", "wake_word")
    os.makedirs(model_dir, exist_ok=True)

    print("\n" + "=" * 50)
    print("  WAKE WORD MODEL EGITIMI")
    print("=" * 50)

    # 1. Veri yükleme
    print("\n[1/4] Veri yukleniyor...")
    X, y = load_dataset(data_dir)

    if len(X) < 20:
        print("\n[HATA] Yetersiz veri! En az 20 ornek gerekli.")
        print("  Once veri toplayin: python collect_wake_word_data.py --mode positive --count 50")
        sys.exit(1)

    # Reshape for Conv2D: (samples, time, mels, 1)
    X = X[..., np.newaxis]
    print(f"  Veri boyutu: X={X.shape}, y={y.shape}")
    print(f"  Pozitif: {np.sum(y == 1)}, Negatif: {np.sum(y == 0)}")

    # 2. Train/Validation split
    print("\n[2/4] Veri bolunuyor (80/20)...")
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    split = int(0.8 * len(X))

    X_train, X_val = X[indices[:split]], X[indices[split:]]
    y_train, y_val = y[indices[:split]], y[indices[split:]]
    print(f"  Egitim: {len(X_train)} | Dogrulama: {len(X_val)}")

    # 3. Model oluştur ve eğit
    print("\n[3/4] Model egitiliyor...")
    input_shape = X_train.shape[1:]
    model = build_model(input_shape)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=20,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=10,
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # Sonuçlar
    val_acc = max(history.history["val_accuracy"])
    print(f"\n  En iyi dogrulama dogrulugu: {val_acc:.4f}")

    # 4. TFLite'a dönüştür
    print("\n[4/4] TFLite modele donusturuluyor...")
    keras_path = os.path.join(model_dir, "hey_friend_keras.h5")
    model.save(keras_path)

    tflite_path = os.path.join(model_dir, "hey_friend_quantized.tflite")
    convert_to_tflite(model, tflite_path)

    print("\n" + "=" * 50)
    print("  EGITIM TAMAMLANDI!")
    print(f"  Keras : {keras_path}")
    print(f"  TFLite: {tflite_path}")
    print(f"  Dogruluk: {val_acc:.2%}")
    print("=" * 50)

    # Matplotlib grafik (varsa)
    try:
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(history.history["loss"], label="train")
        ax1.plot(history.history["val_loss"], label="val")
        ax1.set_title("Loss")
        ax1.legend()

        ax2.plot(history.history["accuracy"], label="train")
        ax2.plot(history.history["val_accuracy"], label="val")
        ax2.set_title("Accuracy")
        ax2.legend()

        plot_path = os.path.join(model_dir, "training_history.png")
        plt.savefig(plot_path, dpi=100, bbox_inches="tight")
        print(f"\n  Egitim grafigi: {plot_path}")
    except ImportError:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wake Word Model Egitimi")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    train(args.epochs, args.batch_size)
