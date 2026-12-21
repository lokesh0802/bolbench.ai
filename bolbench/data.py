"""Read IndicVoices and save a small, repeatable sample."""

import io
import logging
import os
import re
import unicodedata
from collections import Counter
from itertools import islice

import soundfile as sf

from bolbench.files import audio_hash, fingerprint, now, read_json, save_json


def district_key(text):
    text = unicodedata.normalize("NFC", str(text)).casefold()
    return " ".join(re.sub(r"[-_,]", " ", text).split())


def load_regions(path):
    regions = read_json(path)
    if not isinstance(regions, dict) or not regions:
        raise ValueError("regions.json must contain region names and lists of district names.")
    assigned = set()
    for region, districts in regions.items():
        if not isinstance(districts, list) or not districts:
            raise ValueError(f"Add district names for {region}.")
        for district in districts:
            if not isinstance(district, str) or not district.strip():
                raise ValueError("District names must be non-empty strings.")
            key = district_key(district)
            if key in assigned:
                raise ValueError(f"District {district} is listed more than once.")
            assigned.add(key)
    return regions


def find_region(district, regions):
    key = district_key(district)
    for region, districts in regions.items():
        if key in {district_key(name) for name in districts}:
            return region
    return None


def open_dataset(settings, revision):
    from datasets import Audio, load_dataset

    dataset = load_dataset(
        settings["dataset_id"],
        settings["config"],
        split=settings["split"],
        revision=revision,
        streaming=True,
        token=os.getenv("HF_TOKEN") or None,
    )
    columns = dataset.column_names or []
    required = [
        settings[key]
        for key in ["audio_column", "text_column", "district_column", "speaker_column"]
    ]
    missing = set(required) - set(columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}. Available: {columns}. Update .env.")
    # SoundFile reads the bytes later. No TorchCodec/FFmpeg setup is needed for WAV/FLAC.
    return dataset.cast_column(settings["audio_column"], Audio(decode=False))


def inspect_dataset(settings, limit):
    if limit < 1:
        raise ValueError("--limit must be at least 1.")
    logging.info(
        "opening dataset=%s config=%s split=%s",
        settings["dataset_id"],
        settings["config"],
        settings["split"],
    )
    dataset = open_dataset(settings, settings["revision"])
    print("Columns:", ", ".join(dataset.column_names))
    regions = load_regions(settings["regions_file"])
    districts, counts = Counter(), Counter()
    scanned = 0
    for row in islice(dataset, limit):
        if scanned == 0:
            for column in ["text_column", "district_column", "speaker_column"]:
                name = settings[column]
                print(f"Example {name}: {str(row[name])[:160]}")
        district = str(row.get(settings["district_column"]) or "(missing)")
        districts[district] += 1
        counts[find_region(district, regions) or "unmapped"] += 1
        scanned += 1
    print(f"\nScanned {scanned} rows (a prefix, not a coverage guarantee).")
    print("Region matches:", dict(counts))
    print("Districts:", dict(districts.most_common(40)))
    print("Check region names and transcript quality before downloading.")


def decode_audio(audio):
    if not isinstance(audio, dict):
        raise ValueError("Expected an audio dictionary from Audio(decode=False).")
    source = io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else audio.get("path")
    if not source:
        raise ValueError("This record has no readable audio.")
    samples, rate = sf.read(source, dtype="float32", always_2d=True)
    return samples.mean(axis=1), rate


def download(settings):
    from huggingface_hub import HfApi

    from bolbench.scoring import normalize

    run_dir = settings["run_dir"]
    logging.info("starting download into %s", run_dir)
    regions = load_regions(settings["regions_file"])
    sample_settings = {
        key: settings[key]
        for key in [
            "dataset_id",
            "config",
            "split",
            "revision",
            "text_column",
            "audio_column",
            "district_column",
            "speaker_column",
            "per_region",
            "max_per_speaker",
            "min_seconds",
            "max_seconds",
            "max_scan",
            "seed",
            "shuffle_buffer",
        ]
    }
    sample_settings["regions"] = regions
    sample_hash = fingerprint(sample_settings)
    metadata_path = run_dir / "dataset.json"
    manifest_path = run_dir / "manifest.json"
    if metadata_path.exists():
        metadata = read_json(metadata_path)
        if metadata["settings_hash"] != sample_hash:
            raise ValueError("Dataset settings changed. Set RUN_DIR to a new folder in .env.")
        manifest = read_json(manifest_path) if manifest_path.exists() else []
    else:
        if manifest_path.exists():
            raise ValueError("Found a manifest without dataset.json. Use a new RUN_DIR.")
        revision = (
            HfApi()
            .dataset_info(
                settings["dataset_id"],
                revision=settings["revision"],
                token=os.getenv("HF_TOKEN") or None,
            )
            .sha
        )
        metadata = {
            "settings": sample_settings,
            "settings_hash": sample_hash,
            "resolved_revision": revision,
            "created_at": now(),
            "demo": False,
        }
        manifest = []
        save_json(metadata_path, metadata)

    for clip in manifest:
        if audio_hash(run_dir / clip["file"]) != clip["audio_sha256"]:
            raise ValueError("A saved audio file changed. Restore it or use a new RUN_DIR.")
    counts = Counter(clip["region"] for clip in manifest)
    speakers = Counter(clip["speaker_id"] for clip in manifest)
    seen_audio = {clip["audio_sha256"] for clip in manifest}
    saved_indices = {clip["source_index"] for clip in manifest}
    rejected = Counter()
    unmatched = Counter()
    scanned = 0
    if all(counts[region] >= settings["per_region"] for region in regions):
        print("Already complete:", dict(counts))
        return
    dataset = open_dataset(settings, metadata["resolved_revision"]).shuffle(
        seed=settings["seed"],
        buffer_size=settings["shuffle_buffer"],
    )
    (run_dir / "clips").mkdir(parents=True, exist_ok=True)
    try:
        for index, row in enumerate(islice(dataset, settings["max_scan"])):
            scanned += 1
            if all(counts[region] >= settings["per_region"] for region in regions):
                break
            if index in saved_indices:
                continue
            district = str(row.get(settings["district_column"]) or "")
            region = find_region(district, regions)
            if region is None:
                unmatched[district or "(missing)"] += 1
                continue
            if counts[region] >= settings["per_region"]:
                continue
            text = row.get(settings["text_column"])
            speaker = str(row.get(settings["speaker_column"]) or "").strip()
            if not isinstance(text, str) or not normalize(text) or not speaker:
                rejected["missing_text_or_speaker"] += 1
                continue
            if speakers[speaker] >= settings["max_per_speaker"]:
                rejected["speaker_limit"] += 1
                continue
            try:
                samples, rate = decode_audio(row[settings["audio_column"]])
            except (ValueError, RuntimeError, OSError):
                rejected["unreadable_audio"] += 1
                continue
            duration = len(samples) / rate
            if not settings["min_seconds"] <= duration <= settings["max_seconds"]:
                rejected["duration"] += 1
                continue
            clip_id = f"clip_{index:07d}"
            relative_file = f"clips/{clip_id}.wav"
            file_path = run_dir / relative_file
            sf.write(file_path, samples, rate, subtype="PCM_16")
            digest = audio_hash(file_path)
            if digest in seen_audio:
                file_path.unlink()
                rejected["duplicate_audio"] += 1
                continue
            manifest.append(
                {
                    "id": clip_id,
                    "region": region,
                    "district": district,
                    "speaker_id": speaker,
                    "language": str(row.get("lang") or settings["config"]),
                    "transcript": text.strip(),
                    "duration": round(duration, 4),
                    "file": relative_file,
                    "audio_sha256": digest,
                    "sample_rate": rate,
                    "source_index": index,
                }
            )
            counts[region] += 1
            speakers[speaker] += 1
            seen_audio.add(digest)
            save_json(manifest_path, manifest)
            logging.info("saved clip=%s coverage=%s", clip_id, dict(counts))
    finally:
        metadata.update(
            {
                "updated_at": now(),
                "scanned_last_attempt": scanned,
                "counts": {region: counts[region] for region in regions},
                "complete": all(counts[r] >= settings["per_region"] for r in regions),
                "rejected_last_attempt": dict(rejected),
                "unmatched_districts": dict(unmatched.most_common(50)),
            }
        )
        save_json(metadata_path, metadata)
        save_json(manifest_path, manifest)
    print("Saved coverage:", metadata["counts"])
    if not metadata["complete"]:
        raise ValueError(
            "The requested region quota was not reached. Saved clips are usable as a smaller "
            "pilot. Inspect dataset.json; do not claim 300 clips or five-region coverage. "
            "For different sampling settings, use a new RUN_DIR."
        )
