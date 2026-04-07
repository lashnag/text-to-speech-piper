import io
import logging
import tempfile
import threading
import urllib.request
import wave
from pathlib import Path

from piper import PiperVoice  # type: ignore
from pydub import AudioSegment

MODELS_DIR = Path(tempfile.gettempdir()) / "piper_models"
BASE_HF = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"

# ── Конфигурация голосов ───────────────────────────────────────────────────────
# Язык зашит в модель — выбор голоса = выбор языка.
# Добавить новый голос: вписать запись в VOICES_CONFIG и SPEAKERS.

VOICES_CONFIG = {
    # Russian
    "ru_dmitri": {
        "model":   "ru_RU-dmitri-medium",
        "hf_path": "ru/ru_RU/dmitri/medium",
        "gender":  "male",
    },
    "ru_irina": {
        "model":   "ru_RU-irina-medium",
        "hf_path": "ru/ru_RU/irina/medium",
        "gender":  "female",
    },
    "ru_ruslan": {
        "model":   "ru_RU-ruslan-medium",
        "hf_path": "ru/ru_RU/ruslan/medium",
        "gender":  "male",
    },
    "ru_denis": {
        "model":   "ru_RU-denis-medium",
        "hf_path": "ru/ru_RU/denis/medium",
        "gender":  "male",
    },
    # English
    "en_ryan": {
        "model":   "en_US-ryan-high",
        "hf_path": "en/en_US/ryan/high",
        "gender":  "male",
    },
    "en_lessac": {
        "model":   "en_US-lessac-high",
        "hf_path": "en/en_US/lessac/high",
        "gender":  "female",
    },
    "en_amy": {
        "model":   "en_US-amy-medium",
        "hf_path": "en/en_US/amy/medium",
        "gender":  "female",
    },
    # Spanish
    "es_claude": {
        "model":   "es_MX-claude-high",
        "hf_path": "es/es_MX/claude/high",
        "gender":  "female",
    },
    "es_davefx": {
        "model":   "es_ES-davefx-medium",
        "hf_path": "es/es_ES/davefx/medium",
        "gender":  "male",
    },
}

SPEAKERS: dict[str, set[str]] = {
    "ru": {"ru_dmitri", "ru_irina", "ru_ruslan", "ru_denis"},
    "en": {"en_ryan", "en_lessac", "en_amy"},
    "es": {"es_claude", "es_davefx"},
}

DEFAULT_SPEAKERS: dict[str, str] = {
    "ru": "ru_dmitri",
    "en": "en_ryan",
    "es": "es_claude",
}

_voice_cache: dict[str, PiperVoice] = {}
_cache_lock = threading.Lock()
_download_locks: dict[str, threading.Lock] = {}
_dl_lock_global = threading.Lock()


# ── Загрузка модели ────────────────────────────────────────────────────────────

def _get_download_lock(speaker: str) -> threading.Lock:
    with _dl_lock_global:
        if speaker not in _download_locks:
            _download_locks[speaker] = threading.Lock()
        return _download_locks[speaker]


def _ensure_model_files(speaker: str) -> tuple[Path, Path]:
    cfg = VOICES_CONFIG[speaker]
    model_name = cfg["model"]
    model_path = MODELS_DIR / f"{model_name}.onnx"
    config_path = MODELS_DIR / f"{model_name}.onnx.json"

    with _get_download_lock(speaker):
        if not model_path.exists() or not config_path.exists():
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            for filename, dest in [
                (f"{model_name}.onnx",      model_path),
                (f"{model_name}.onnx.json", config_path),
            ]:
                if not dest.exists():
                    url = f"{BASE_HF}/{cfg['hf_path']}/{filename}?download=true"
                    logging.getLogger().info(f"Downloading {filename}...")
                    urllib.request.urlretrieve(url, dest)
                    logging.getLogger().info(f"Downloaded {filename}")

    return model_path, config_path


def _get_voice(speaker: str) -> PiperVoice:
    if speaker not in _voice_cache:
        with _cache_lock:
            if speaker not in _voice_cache:
                model_path, config_path = _ensure_model_files(speaker)
                logging.getLogger().info(f"Loading Piper voice: {speaker}")
                _voice_cache[speaker] = PiperVoice.load(
                    str(model_path),
                    config_path=str(config_path),
                    use_cuda=False,
                )
                logging.getLogger().info(f"Loaded Piper voice: {speaker}")
    return _voice_cache[speaker]


def preload_default_voices():
    """Скачать и загрузить дефолтные голоса при старте."""
    for lang, speaker in DEFAULT_SPEAKERS.items():
        try:
            _get_voice(speaker)
            logging.getLogger().info(f"Preloaded default voice: {speaker} ({lang})")
        except Exception as e:
            logging.getLogger().warning(f"Could not preload {speaker}: {e}")


# ── Валидация ──────────────────────────────────────────────────────────────────

def get_default_speaker(language: str) -> str:
    if language not in DEFAULT_SPEAKERS:
        raise ValueError(
            f"Unsupported language: '{language}'. "
            f"Available: {sorted(DEFAULT_SPEAKERS)}"
        )
    return DEFAULT_SPEAKERS[language]


def validate_speaker(speaker: str, language: str):
    allowed = SPEAKERS.get(language)
    if allowed is None:
        raise ValueError(
            f"Unsupported language: '{language}'. "
            f"Available: {sorted(SPEAKERS)}"
        )
    if speaker not in allowed:
        raise ValueError(
            f"Speaker '{speaker}' is not available for language '{language}'. "
            f"Available: {sorted(allowed)}"
        )


# ── Синтез ─────────────────────────────────────────────────────────────────────

def synthesize(text: str, speaker: str, language: str) -> bytes:
    logging.getLogger().info(
        f"Synthesizing: speaker={speaker}, text_length={len(text)}, text={text}"
    )
    voice = _get_voice(speaker)

    chunks = list(voice.synthesize(text))
    if not chunks:
        raise ValueError("Piper returned no audio chunks")

    sample_rate = chunks[0].sample_rate
    # Собираем float32-фреймы → конвертируем в int16 PCM
    import numpy as np
    pcm_int16 = np.concatenate([c.audio_float_array for c in chunks])
    pcm_int16 = (pcm_int16 * 32767).clip(-32768, 32767).astype(np.int16)
    raw_audio = pcm_int16.tobytes()

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)       # 16-bit
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(raw_audio)

    wav_buf.seek(0)

    ogg_buf = io.BytesIO()
    AudioSegment.from_wav(wav_buf).export(
        ogg_buf, format="ogg", codec="libopus", parameters=["-vbr", "on"]
    )
    ogg_buf.seek(0)
    return ogg_buf.read()