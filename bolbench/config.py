import os
from pathlib import Path

from dotenv import load_dotenv


def load_settings():
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    def value(name, default=""):
        return os.getenv(name, default).strip()

    settings = {
        "dataset_id": value("DATASET_ID", "ai4bharat/IndicVoices"),
        "config": value("DATASET_CONFIG", "hindi"),
        "split": value("DATASET_SPLIT", "valid"),
        "revision": value("DATASET_REVISION", "main"),
        "text_column": value("TEXT_COLUMN", "text"),
        "audio_column": value("AUDIO_COLUMN", "audio_filepath"),
        "district_column": value("DISTRICT_COLUMN", "district"),
        "speaker_column": value("SPEAKER_COLUMN", "speaker_id"),
        "regions_file": Path(value("REGIONS_FILE", "regions.json")),
        "per_region": int(value("PER_REGION", "60")),
        "max_per_speaker": int(value("MAX_PER_SPEAKER", "3")),
        "min_seconds": float(value("MIN_SECONDS", "2")),
        "max_seconds": float(value("MAX_SECONDS", "15")),
        "max_scan": int(value("MAX_SCAN", "20000")),
        "seed": int(value("SHUFFLE_SEED", "42")),
        "shuffle_buffer": int(value("SHUFFLE_BUFFER", "100")),
        "run_dir": Path(value("RUN_DIR", "data/run")),
        "site_dir": Path(value("SITE_DIR", "site")),
        "repo_url": value("REPO_URL"),
        "language": value("ASR_LANGUAGE", "hi"),
        "max_retries": int(value("MAX_RETRIES", "3")),
        "retry_seconds": float(value("RETRY_SECONDS", "10")),
        "timeout": float(value("REQUEST_TIMEOUT_SECONDS", "120")),
    }
    for engine, default in [
        ("groq", "whisper-large-v3-turbo"),
        ("gemini", ""),
        ("sarvam", "saaras:v4"),
        ("local", "small"),
    ]:
        settings[f"{engine}_model"] = value(f"{engine.upper()}_MODEL", default)
    settings["sarvam_mode"] = value("SARVAM_MODE", "transcribe")
    settings["local_device"] = value("LOCAL_DEVICE", "cpu")
    settings["local_compute_type"] = value("LOCAL_COMPUTE_TYPE", "int8")
    settings["groq_delay"] = float(value("GROQ_DELAY_SECONDS", "3.2"))
    settings["gemini_delay"] = float(value("GEMINI_DELAY_SECONDS", "5"))
    settings["sarvam_delay"] = float(value("SARVAM_DELAY_SECONDS", "0.5"))
    for key in ["per_region", "max_per_speaker", "max_scan", "shuffle_buffer", "timeout"]:
        if settings[key] <= 0:
            raise ValueError(f"{key.upper()} must be greater than zero.")
    for key in ["max_retries", "retry_seconds", "groq_delay", "gemini_delay", "sarvam_delay"]:
        if settings[key] < 0:
            raise ValueError(f"{key.upper()} cannot be negative.")
    if not 0 < settings["min_seconds"] <= settings["max_seconds"]:
        raise ValueError("Use 0 < MIN_SECONDS <= MAX_SECONDS.")
    return settings
