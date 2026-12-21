from pathlib import Path

import pytest

from bolbench.files import fingerprint, read_json, save_json
from bolbench.scoring import score_run


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "bolbench.reporting.make_heatmap", lambda path, summary: path.write_bytes(b"test")
    )
    manifest = [
        {
            "id": "a",
            "region": "north",
            "transcript": "pay 500",
            "file": "a.wav",
            "speaker_id": "s1",
            "duration": 2,
            "audio_sha256": "test",
        },
        {
            "id": "b",
            "region": "south",
            "transcript": "send 100",
            "file": "b.wav",
            "speaker_id": "s2",
            "duration": 2,
            "audio_sha256": "test",
        },
    ]
    save_json(tmp_path / "manifest.json", manifest)
    save_json(
        tmp_path / "dataset.json",
        {
            "demo": False,
            "resolved_revision": "test-revision",
            "settings": {
                "regions": {"north": [], "south": [], "missing": []},
                "per_region": 1,
                "dataset_id": "test",
                "config": "hindi",
            },
        },
    )
    for engine in ["groq", "gemini"]:
        save_json(
            tmp_path / f"hyp_{engine}.json",
            {
                "engine": engine,
                "model": "test-model",
                "manifest_hash": fingerprint(manifest),
                "items": {
                    row["id"]: {"status": "ok", "text": row["transcript"]} for row in manifest
                },
            },
        )
    return tmp_path


def test_report_has_coverage_and_null_for_missing_region(run):
    summary = score_run(run, run / "site", ["groq", "gemini"])
    assert summary["compared_clips"] == 2
    assert summary["partial"] is True
    assert summary["region_counts"]["missing"] == 0
    assert [row for row in summary["regions"] if row["region"] == "missing"][0]["wer"] is None
    assert "PARTIAL PILOT" in (run / "RESULTS.md").read_text()
    for name in [
        "index.html",
        "app.js",
        "style.css",
        "results.json",
        "scorecard.csv",
        "heatmap.png",
    ]:
        assert (run / "site" / name).exists()


def test_partial_run_uses_same_clip_intersection(run):
    output = read_json(run / "hyp_gemini.json")
    output["items"]["b"] = {"status": "error"}
    save_json(run / "hyp_gemini.json", output)
    with pytest.raises(ValueError, match="incomplete"):
        score_run(run, run / "site", ["groq", "gemini"])
    result = score_run(run, run / "site", ["groq", "gemini"], allow_partial=True)
    assert result["compared_clips"] == 1
    assert result["excluded_clips"] == 1
    assert all(row["clips"] == 1 for row in result["leaderboard"])
    assert result["gaps"] == []


def test_changed_manifest_rejected(run):
    manifest = read_json(run / "manifest.json")
    manifest[0]["transcript"] = "a different reference"
    save_json(run / "manifest.json", manifest)
    with pytest.raises(ValueError, match="does not match"):
        score_run(run, run / "site", ["groq"])


def test_unknown_prediction_ids_rejected(run):
    output = read_json(run / "hyp_groq.json")
    output["items"]["not-a-clip"] = {"status": "ok", "text": "hello"}
    save_json(run / "hyp_groq.json", output)
    with pytest.raises(ValueError, match="unknown clip"):
        score_run(run, run / "site", ["groq"])


def test_empty_shared_set_rejected(run):
    output = read_json(run / "hyp_groq.json")
    output["items"] = {}
    save_json(run / "hyp_groq.json", output)
    with pytest.raises(ValueError, match="No clips"):
        score_run(run, run / "site", ["groq"], allow_partial=True)


def test_demo_is_labelled_and_separate(tmp_path):
    from bolbench.demo import run_demo

    summary = run_demo(tmp_path / "demo")
    assert summary["demo"] is True
    assert summary["compared_clips"] == 10
    assert "DEMO ONLY" in (tmp_path / "demo" / "RESULTS.md").read_text()
    assert not (tmp_path / "manifest.json").exists()
    assert not (tmp_path / "demo" / "site" / "results.json").exists()
    assert (tmp_path / "demo" / "site" / "DEMO_NOTICE.txt").exists()


def test_environment_file_is_ignored():
    rules = Path(".gitignore").read_text().splitlines()
    assert ".env" in rules
    assert "!.env.example" in rules
