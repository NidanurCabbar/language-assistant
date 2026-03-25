#!/usr/bin/env python3
"""
TTS (Piper) Test Scripti
Tum dillerde ses uretimini test eder.

Kullanim:
    python test_tts.py --lang en tr ko ja --play
"""
import argparse
import os
import sys
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

TEST_SENTENCES = {
    "en": "Hello! I am your language learning assistant. Let's practice together!",
    "tr": "Merhaba! Ben senin dil ogrenme asistaninim. Birlikte pratik yapalim!",
    "ko": "안녕하세요! 저는 당신의 언어 학습 도우미입니다.",
    "ja": "こんにちは！私はあなたの言語学習アシスタントです。",
}

PIPER_BIN = "/usr/local/bin/piper"

MODELS = {
    "en": {
        "model": os.path.join(PROJECT_ROOT, "models/piper/en/en_US-lessac-medium.onnx"),
        "config": os.path.join(PROJECT_ROOT, "models/piper/en/en_US-lessac-medium.onnx.json"),
    },
    "tr": {
        "model": os.path.join(PROJECT_ROOT, "models/piper/tr/tr_TR-dfki-medium.onnx"),
        "config": os.path.join(PROJECT_ROOT, "models/piper/tr/tr_TR-dfki-medium.onnx.json"),
    },
    "ko": {
        "model": os.path.join(PROJECT_ROOT, "models/piper/ko/ko_KR-kss-medium.onnx"),
        "config": os.path.join(PROJECT_ROOT, "models/piper/ko/ko_KR-kss-medium.onnx.json"),
    },
    "ja": {
        "model": os.path.join(PROJECT_ROOT, "models/piper/ja/ja_JP-kokoro-medium-v1.1.onnx"),
        "config": os.path.join(PROJECT_ROOT, "models/piper/ja/ja_JP-kokoro-medium-v1.1.onnx.json"),
    },
}


def test_tts(lang: str, play: bool = False):
    """Belirtilen dilde TTS testi."""
    if lang not in MODELS:
        print(f"  [FAIL] Bilinmeyen dil: {lang}")
        return False

    model_info = MODELS[lang]
    text = TEST_SENTENCES[lang]
    output_wav = os.path.join(PROJECT_ROOT, "logs", f"test_tts_{lang}.wav")

    print(f"\n  Dil: {lang.upper()}")
    print(f"  Metin: {text}")
    print(f"  Model: {os.path.basename(model_info['model'])}")

    # Model dosyası var mı?
    if not os.path.exists(model_info["model"]):
        print(f"  [FAIL] Model dosyasi bulunamadi: {model_info['model']}")
        return False

    # Piper binary var mı?
    if not os.path.exists(PIPER_BIN):
        print(f"  [FAIL] Piper binary bulunamadi: {PIPER_BIN}")
        return False

    try:
        import time
        start = time.time()

        cmd = [
            PIPER_BIN,
            "--model", model_info["model"],
            "--config", model_info["config"],
            "--output_file", output_wav,
        ]

        proc = subprocess.run(
            cmd,
            input=text.encode("utf-8"),
            capture_output=True,
            timeout=15,
        )

        elapsed = time.time() - start

        if proc.returncode != 0:
            print(f"  [FAIL] Piper hatasi: {proc.stderr.decode()[:200]}")
            return False

        file_size = os.path.getsize(output_wav) if os.path.exists(output_wav) else 0
        print(f"  [OK] Ses uretildi: {output_wav} ({file_size//1024}KB, {elapsed:.2f}s)")

        # Çal
        if play and os.path.exists(output_wav):
            print(f"  Caliniyor...")
            subprocess.run(["aplay", output_wav], timeout=10,
                           capture_output=True)

        return True

    except subprocess.TimeoutExpired:
        print(f"  [FAIL] Zaman asimi (15s)")
        return False
    except Exception as e:
        print(f"  [FAIL] Hata: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="TTS Test")
    parser.add_argument("--lang", nargs="+", default=["en", "tr", "ko", "ja"],
                        help="Test edilecek diller")
    parser.add_argument("--play", action="store_true",
                        help="Sesi cal")
    args = parser.parse_args()

    os.makedirs(os.path.join(PROJECT_ROOT, "logs"), exist_ok=True)

    print("=" * 50)
    print("  PIPER TTS TEST")
    print("=" * 50)

    results = {}
    for lang in args.lang:
        results[lang] = test_tts(lang, args.play)

    print(f"\n{'='*50}")
    print("  SONUCLAR:")
    for lang, ok in results.items():
        status = "OK" if ok else "FAIL"
        print(f"    {lang.upper()}: [{status}]")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
