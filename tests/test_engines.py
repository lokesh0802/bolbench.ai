from types import SimpleNamespace

import pytest

from bolbench.config import load_settings
from bolbench.engines import call_with_retry, make_engine, transcribe
from bolbench.files import audio_hash, read_json, save_json


def test_transcribe_saves_errors_and_resumes_without_repeating_success(tmp_path, monkeypatch):
    settings = load_settings()
    settings.update({"run_dir": tmp_path, "groq_delay": 0})
    manifest = []
    for name in ["a", "b"]:
        path = tmp_path / f"{name}.wav"
        path.write_bytes(b"fixture audio")
        manifest.append(
            {
                "id": name,
                "file": path.name,
                "audio_sha256": audio_hash(path),
                "transcript": "hello",
                "duration": 2,
                "region": "north",
            }
        )
    save_json(tmp_path / "manifest.json", manifest)
    calls = []

    def recognize(path):
        calls.append(path.name)
        if path.name == "b.wav":
            raise RuntimeError("fake failure containing a secret")
        return "hello"

    monkeypatch.setattr("bolbench.engines.make_engine", lambda *_: recognize)
    with pytest.raises(ValueError, match="stopped") as error:
        transcribe(settings, "groq")
    assert "secret" not in str(error.value)
    output = read_json(tmp_path / "hyp_groq.json")
    assert output["items"]["a"]["status"] == "ok"
    assert output["items"]["b"]["status"] == "error"
    assert "secret" not in str(output)
    calls.clear()

    def recovered(path):
        calls.append(path.name)
        return ""

    monkeypatch.setattr("bolbench.engines.make_engine", lambda *_: recovered)
    transcribe(settings, "groq")
    assert calls == ["b.wav"]
    assert read_json(tmp_path / "hyp_groq.json")["items"]["b"]["text"] == ""
    settings["groq_model"] = "different-model"
    with pytest.raises(ValueError, match="changed"):
        transcribe(settings, "groq")


def test_rate_limit_retries_but_authentication_does_not(monkeypatch, tmp_path):
    settings = load_settings()
    settings.update({"max_retries": 2, "retry_seconds": 1})
    delays, attempts = [], []
    monkeypatch.setattr("bolbench.engines.time.sleep", delays.append)

    def limited(path):
        attempts.append(path)
        if len(attempts) < 3:
            error = RuntimeError("rate limited")
            error.status_code = 429
            error.response = SimpleNamespace(headers={"retry-after": "3"})
            raise error
        return "hello"

    assert call_with_retry(limited, tmp_path, settings) == "hello"
    assert delays == [3, 3]
    attempts.clear()

    def unauthorized(path):
        attempts.append(path)
        error = RuntimeError("unauthorized")
        error.status_code = 401
        raise error

    with pytest.raises(RuntimeError):
        call_with_retry(unauthorized, tmp_path, settings)
    assert len(attempts) == 1


def test_missing_key_fails_before_request(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        make_engine({"groq_model": "test", "language": "hi"}, "groq")


def test_gemini_uses_audio_part_and_transcription_prompt(tmp_path, monkeypatch):
    from bolbench.engines import PROMPT

    captured = {}

    def generate(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(text=" नमस्ते ")

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(
        "google.genai.Client",
        lambda **_: SimpleNamespace(models=SimpleNamespace(generate_content=generate)),
    )
    settings = {"gemini_model": "test-model", "language": "hi", "timeout": 5}
    path = tmp_path / "audio.wav"
    path.write_bytes(b"test-audio")
    assert make_engine(settings, "gemini")(path).strip() == "नमस्ते"
    assert captured["contents"][0] == PROMPT
    assert captured["contents"][1].inline_data.mime_type == "audio/wav"
    assert captured["contents"][1].inline_data.data == b"test-audio"
