"""
LLM (Language Model) - Ollama tabanlı.
gemma2:2b veya phi3:mini ile yerel çalışır.
Dil eğitmeni persona'sı ile yanıt üretir.
"""
import logging
import time
from typing import Optional
from src.config_loader import get_config

logger = logging.getLogger(__name__)


# --- Dil Algılama Anahtar Kelimeleri ---
LANG_KEYWORDS = {
    "ko": ["korece", "korean", "한국어", "hangul"],
    "ja": ["japonca", "japanese", "日本語", "nihongo"],
    "en": ["ingilizce", "english", "inglizce"],
}


class LanguageModel:
    """Ollama LLM istemcisi."""

    def __init__(self):
        cfg = get_config()["llm"]
        self.model = cfg["model"]
        self.base_url = cfg["base_url"]
        self.timeout = cfg["timeout"]
        self.max_tokens = cfg["max_tokens"]
        self.temperature = cfg["temperature"]
        self.system_template = cfg["system_prompt_template"]
        self._client = None
        self._current_lang = get_config()["languages"]["default_target"]
        self._conversation_history = []

    def initialize(self):
        """Ollama bağlantısını test et."""
        import ollama

        self._client = ollama.Client(host=self.base_url)

        # Bağlantı testi
        try:
            models = self._client.list()
            model_names = [m.model for m in models.models]
            logger.info("Ollama baglantisi basarili. Modeller: %s", model_names)

            if not any(self.model in name for name in model_names):
                logger.warning(
                    "Model '%s' bulunamadi! Mevcut: %s", self.model, model_names
                )
        except Exception as e:
            logger.error("Ollama baglanti hatasi: %s", e)
            raise ConnectionError(f"Ollama'ya baglanamadi: {e}")

    def detect_target_language(self, text: str) -> str:
        """Kullanıcı metninden hedef dili algıla."""
        text_lower = text.lower()
        for lang_code, keywords in LANG_KEYWORDS.items():
            for kw in keywords:
                if kw in text_lower:
                    if lang_code != self._current_lang:
                        logger.info("Hedef dil degisti: %s -> %s",
                                    self._current_lang, lang_code)
                        self._current_lang = lang_code
                        self._conversation_history.clear()
                    return lang_code
        return self._current_lang

    def chat(self, user_text: str) -> str:
        """
        Kullanıcı mesajına yanıt üret.
        Args:
            user_text: Kullanıcının söylediği metin
        Returns:
            Asistan yanıtı
        """
        if self._client is None:
            raise RuntimeError("Ollama baslatilmamis, once initialize() cagirin")

        # Dil algılama
        target_lang = self.detect_target_language(user_text)

        # Sistem mesajı
        lang_names = {"en": "English", "ko": "Korean", "ja": "Japanese"}
        system_msg = self.system_template.format(
            target_lang=lang_names.get(target_lang, "English")
        )

        # Konuşma geçmişine ekle
        self._conversation_history.append({
            "role": "user",
            "content": user_text,
        })

        # Geçmiş çok uzunsa kırp (RAM tasarrufu)
        if len(self._conversation_history) > 10:
            self._conversation_history = self._conversation_history[-6:]

        messages = [
            {"role": "system", "content": system_msg},
            *self._conversation_history,
        ]

        start = time.time()
        try:
            response = self._client.chat(
                model=self.model,
                messages=messages,
                options={
                    "num_predict": self.max_tokens,
                    "temperature": self.temperature,
                },
            )
            reply = response["message"]["content"].strip()
        except Exception as e:
            logger.error("LLM hatasi: %s", e)
            reply = "Uzgunum, su an yanit uretemiyorum. Lutfen tekrar deneyin."

        elapsed = time.time() - start

        # Yanıtı geçmişe ekle
        self._conversation_history.append({
            "role": "assistant",
            "content": reply,
        })

        logger.info(
            "LLM yanit (lang=%s, sure=%.1fs): '%s'",
            target_lang, elapsed,
            reply[:80] + "..." if len(reply) > 80 else reply,
        )

        return reply

    def get_current_language(self) -> str:
        """Aktif hedef dili döndür."""
        return self._current_lang

    def reset_conversation(self):
        """Konuşma geçmişini sıfırla."""
        self._conversation_history.clear()
        logger.info("Konusma gecmisi sifirlandi")
