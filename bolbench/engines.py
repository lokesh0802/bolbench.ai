"""Small speech-to-text adapters, plus a shared save-and-resume loop."""

import logging
import os
import time
from importlib.metadata import PackageNotFoundError, version

from bolbench.files import audio_hash, fingerprint, load_manifest, now, read_json, save_json

PROMPT = (
    "Transcribe this audio exactly as spoken, without translating. "
    "Write Hindi in Devanagari and English words in English. "
    "Output only the transcription, with no labels, explanation or markdown."
)


def make_engine(settings, engine):
    model_name = settings[f"{engine}_model"]
    if not model_name:
        raise ValueError(f"Set {engine.upper()}_MODEL in .env to an available model.")
    language = settings["language"] or None
    key_names = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY", "sarvam": "SARVAM_API_KEY"}
    if engine in key_names and not os.getenv(key_names[engine]):
        raise ValueError(f"Add {key_names[engine]} to .env first.")

    if engine == "groq":
        from groq import Groq

        client = Groq(
            api_key=os.environ["GROQ_API_KEY"], max_retries=0, timeout=settings["timeout"]
        )

        def recognize(path):
            with path.open("rb") as audio:
                options = {"language": language} if language else {}
                return client.audio.transcriptions.create(
                    file=(path.name, audio),
                    model=model_name,
                    temperature=0,
                    response_format="json",
                    **options,
                ).text

    elif engine == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options=types.HttpOptions(
                timeout=int(settings["timeout"] * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

        def recognize(path):
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    PROMPT,
                    types.Part.from_bytes(data=path.read_bytes(), mime_type="audio/wav"),
                ],
                config=types.GenerateContentConfig(temperature=0),
            )
            if response.text is None:
                raise ValueError("Gemini returned no text; check the model and response policy.")
            return response.text

    elif engine == "sarvam":
        try:
            from sarvamai import SarvamAI
        except ImportError:
            raise ValueError("Install Sarvam support first: uv sync") from None

        client = SarvamAI(api_subscription_key=os.environ["SARVAM_API_KEY"])
        mode = settings.get("sarvam_mode", "transcribe")

        def recognize(path):
            with path.open("rb") as audio:
                response = client.speech_to_text.transcribe(
                    file=audio, model=model_name, mode=mode
                )
            text = getattr(response, "transcript", None)
            if text is None and isinstance(response, dict):
                text = response.get("transcript", "")
            if text is None:
                raise ValueError("Sarvam returned no transcript.")
            return text

    else:
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise ValueError("Install local Whisper first: uv sync --extra local") from None
        model = WhisperModel(
            model_name, device=settings["local_device"], compute_type=settings["local_compute_type"]
        )

        def recognize(path):
            segments, _ = model.transcribe(
                str(path),
                language=language,
                task="transcribe",
                vad_filter=True,
                beam_size=5,
                temperature=0,
            )
            return " ".join(segment.text.strip() for segment in segments)

    return recognize


def call_with_retry(recognize, path, settings):
    for attempt in range(settings["max_retries"] + 1):
        try:
            text = recognize(path)
            if not isinstance(text, str):
                raise ValueError("Engine returned a non-text response.")
            return text.strip()
        except Exception as error:
            code = getattr(error, "status_code", getattr(error, "code", None))
            transient = code in {408, 429, 500, 502, 503, 504} or isinstance(
                error, (TimeoutError, ConnectionError)
            )
            transient = transient or type(error).__name__ in {
                "APITimeoutError",
                "APIConnectionError",
            }
            if not transient or attempt == settings["max_retries"]:
                raise
            delay = min(settings["retry_seconds"] * 2**attempt, 60)
            response = getattr(error, "response", None)
            retry_after = getattr(response, "headers", {}).get("retry-after", "")
            try:
                delay = max(delay, float(retry_after))
            except (TypeError, ValueError):
                pass
            print(f"Temporary API error. Retrying after {delay:g}s.", flush=True)
            time.sleep(delay)


def transcribe(settings, engine, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least 1.")
    run_dir = settings["run_dir"]
    manifest = load_manifest(run_dir)
    output_path = run_dir / f"hyp_{engine}.json"
    package = {
        "groq": "groq",
        "gemini": "google-genai",
        "sarvam": "sarvamai",
        "local": "faster-whisper",
    }[engine]
    try:
        sdk_version = version(package)
    except PackageNotFoundError:
        raise ValueError(
            f"Install {package}; for local Whisper run: uv sync --extra local"
        ) from None
    parameters = {"temperature": 0}
    if engine == "gemini":
        parameters["prompt"] = PROMPT
    elif engine == "sarvam":
        parameters["mode"] = settings["sarvam_mode"]
    else:
        parameters["language"] = settings["language"] or None
    if engine == "local":
        parameters.update(
            {
                "vad_filter": True,
                "beam_size": 5,
                "device": settings["local_device"],
                "compute_type": settings["local_compute_type"],
            }
        )
    identity = {
        "engine": engine,
        "model": settings[f"{engine}_model"],
        "manifest_hash": fingerprint(manifest),
        "parameters": parameters,
        "sdk_version": sdk_version,
    }
    output = {**identity, "created_at": now(), "items": {}}
    if output_path.exists():
        output = read_json(output_path)
        if any(output.get(key) != value for key, value in identity.items()):
            raise ValueError("Model, package, parameters or manifest changed. Use a new RUN_DIR.")
    pending = [
        clip for clip in manifest if output["items"].get(clip["id"], {}).get("status") != "ok"
    ]
    if limit:
        pending = pending[:limit]
    if not pending:
        print(f"{engine}: all clips are already saved.")
        return
    logging.info(
        "engine=%s model=%s total=%d pending=%d",
        engine,
        settings[f"{engine}_model"],
        len(manifest),
        len(pending),
    )
    # Validate all audio before sending any requests.
    for clip in manifest:
        if audio_hash(run_dir / clip["file"]) != clip["audio_sha256"]:
            raise ValueError(f"Audio changed for {clip['id']}. Restore it before running.")
    recognize = make_engine(settings, engine)
    delay = settings.get(f"{engine}_delay", 0)
    for index, clip in enumerate(pending):
        if index:
            time.sleep(delay)
        try:
            text = call_with_retry(recognize, run_dir / clip["file"], settings)
            # An empty string is a valid prediction and will count as deletions in WER.
            output["items"][clip["id"]] = {"status": "ok", "text": text, "finished_at": now()}
        except Exception as error:
            code = getattr(error, "status_code", getattr(error, "code", None))
            output["items"][clip["id"]] = {
                "status": "error",
                "error_type": type(error).__name__,
                "status_code": str(code),
                "finished_at": now(),
            }
            save_json(output_path, output)
            raise ValueError(
                f"{engine} stopped at {clip['id']} ({type(error).__name__}, status {code}). "
                "Check the key, model, quota and network. Run the same command to resume."
            ) from None
        save_json(output_path, output)
        logging.info("engine=%s saved=%d/%d clip=%s", engine, index + 1, len(pending), clip["id"])
