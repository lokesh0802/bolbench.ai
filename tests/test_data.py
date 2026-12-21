import io
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from bolbench.config import load_settings
from bolbench.data import download, find_region, load_regions
from bolbench.files import read_json, save_json


def test_district_matching_is_exact():
    regions = {"west": ["pune"], "north": ["New Delhi"]}
    assert find_region("  NEW-DELHI ", regions) == "north"
    assert find_region("pune", regions) == "west"
    assert find_region("not pune", regions) is None


def test_ambiguous_districts_rejected(tmp_path):
    path = tmp_path / "regions.json"
    save_json(path, {"a": ["Delhi"], "b": ["delhi"]})
    with pytest.raises(ValueError, match="more than once"):
        load_regions(path)


def test_sampler_caps_speakers_resumes_and_reports_missing_regions(tmp_path, monkeypatch):
    settings = load_settings()
    regions_file = tmp_path / "regions.json"
    save_json(regions_file, {"north": ["delhi"], "south": ["chennai"]})
    settings.update(
        {
            "run_dir": tmp_path / "run",
            "regions_file": regions_file,
            "per_region": 2,
            "max_per_speaker": 1,
            "max_scan": 20,
        }
    )
    records = []
    for index, (district, speaker) in enumerate(
        [
            ("delhi", "s1"),
            ("delhi", "s1"),
            ("delhi", "s2"),
            ("unknown", "s3"),
        ]
    ):
        buffer = io.BytesIO()
        sf.write(buffer, np.sin(np.arange(32000) * (index + 1) * 0.02), 16000, format="WAV")
        records.append(
            {
                "district": district,
                "speaker_id": speaker,
                "text": "नमस्ते दोस्तों",
                "audio_filepath": {"bytes": buffer.getvalue()},
            }
        )

    class Dataset(list):
        def shuffle(self, **kwargs):
            return self

    monkeypatch.setattr("bolbench.data.open_dataset", lambda *_: Dataset(records))
    monkeypatch.setattr(
        "huggingface_hub.HfApi",
        lambda: SimpleNamespace(dataset_info=lambda *a, **k: SimpleNamespace(sha="fixed-revision")),
    )
    with pytest.raises(ValueError, match="quota"):
        download(settings)
    manifest = read_json(settings["run_dir"] / "manifest.json")
    assert len(manifest) == 2
    metadata = read_json(settings["run_dir"] / "dataset.json")
    assert metadata["counts"] == {"north": 2, "south": 0}
    assert metadata["rejected_last_attempt"]["speaker_limit"] == 1
    with pytest.raises(ValueError, match="quota"):
        download(settings)
    assert read_json(settings["run_dir"] / "manifest.json") == manifest
    settings["per_region"] = 3
    with pytest.raises(ValueError, match="settings changed"):
        download(settings)
