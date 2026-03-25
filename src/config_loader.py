"""
Konfigürasyon yükleyici - config.yaml'ı okur ve doğrular.
"""
import yaml
import os
import logging

logger = logging.getLogger(__name__)

_config = None

def load_config(config_path: str = None) -> dict:
    """Config dosyasını yükle ve cache'le."""
    global _config
    if _config is not None:
        return _config

    if config_path is None:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(base, "config", "config.yaml")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config bulunamadi: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        _config = yaml.safe_load(f)

    logger.info("Config yuklendi: %s", config_path)
    return _config

def get_config() -> dict:
    """Cache'lenmiş config'i döndür."""
    if _config is None:
        return load_config()
    return _config
