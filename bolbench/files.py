import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Check the commands in README.md.")
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    """Replace the file only after writing the whole document."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def audio_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(run_dir):
    manifest = read_json(Path(run_dir) / "manifest.json")
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("The manifest has no clips. Run inspect, then download.")
    seen = set()
    for clip in manifest:
        required = {"id", "region", "transcript", "file", "duration", "audio_sha256"}
        if not required <= clip.keys() or not isinstance(clip["transcript"], str):
            raise ValueError("A manifest entry is missing required fields.")
        if clip["id"] in seen or not clip["transcript"].strip():
            raise ValueError("Manifest IDs must be unique and references must not be empty.")
        seen.add(clip["id"])
    return manifest
