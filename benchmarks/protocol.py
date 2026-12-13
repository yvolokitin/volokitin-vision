"""Pinned development protocol and common detection limit for offline comparisons."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/research-protocol.json"


def locked():
    """Verify the exact UTF-8 bytes before collecting data or replaying a decision."""
    raw = PROTOCOL.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != PROTOCOL.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Research protocol SHA-256 mismatch")
    protocol = json.loads(raw)
    diag = protocol["diagnostic"]
    config = (ROOT / diag["config"]).read_bytes()
    if hashlib.sha256(config).hexdigest() != diag["config_sha256"]:
        raise ValueError("Diagnostic configuration SHA-256 mismatch")
    cfg = json.loads(config)
    timing = protocol["latency"]
    if (cfg["warmup"] != timing["warmups_per_method"] or cfg["repeats"] != timing["shuffled_repeats"]
            or cfg["seed"] != timing["seed"] or cfg["iou"] != diag["iou"]):
        raise ValueError("Diagnostic configuration disagrees with research protocol")
    return protocol, sha, cfg


def top_k(detections, limit):
    """Stable descending score order on the whole frame, across all categories."""
    return sorted(detections, key=lambda d: -d.score)[:limit]
