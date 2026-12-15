"""Export and reload a self-contained VV Query inference checkpoint.

The local Transformers installation supplies the D-FINE architecture. Only
export reads pretrained files. Loading uses the pinned configuration bytes
inside the checkpoint and never calls from_pretrained.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from volokitin_vision.export.files import stage_outputs

from . import query_source as source
from .query_head import KINDS, QueryHead

FORMAT = "vv-query/1"


class _BypassQuality(nn.Module):
    def forward(self, scores, corners):
        return scores


class QueryDetector(nn.Module):
    def __init__(self, core, head, side):
        super().__init__()
        self.side = side
        self.kind = head.kind
        self.head = head
        self.core = core
        del core.denoising_class_embed
        core.config.num_denoising = 0
        decoder = core.decoder
        # The decoder emits corner distributions and intermediate boxes inside
        # its class_embed branch. Keep that branch active without using logits.
        decoder.class_embed = nn.ModuleList(nn.Identity() for _ in decoder.layers)
        decoder.lqe_layers = nn.ModuleList(_BypassQuality() for _ in decoder.layers)
        # The encoder's score head is required to select the initial 300 queries.
        if sum(p.numel() for p in core.parameters()) != 10_222_962:
            raise ValueError("Unexpected VV Query feature extractor layout")

    def forward(self, rgb):
        """Accept Bx3xSxS float32 RGB in [0,1], return logits and normalized cxcywh."""
        if (
            rgb.dtype != torch.float32
            or rgb.ndim != 4
            or rgb.shape[1:] != (3, self.side, self.side)
            or not len(rgb)
        ):
            raise ValueError(f"Expected a float32 RGB batch at side {self.side}")
        out = self.core(rgb)
        return self.head(
            *source.decoder_states(out),
            out.intermediate_predicted_corners[:, -1],
            out.initial_reference_points[:, -1],
            out.intermediate_reference_points[:, -1],
        )


def _validate(config, kind, side):
    if (
        type(config) is not bytes
        or hashlib.sha256(config).hexdigest() != source.CONFIG
        or type(kind) is not str
        or kind not in KINDS
        or type(side) is not int
        or not 320 <= side <= 1280
        or side % 32
    ):
        raise ValueError("Invalid VV Query configuration, head or input side")


def _fingerprint(state, kind, side):
    digest = hashlib.sha256(f"{FORMAT}/{kind}/{side}".encode())
    for key in sorted(state):
        value = state[key]
        digest.update(key.encode())
        digest.update(memoryview(value.contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def export(origin: Path, head: QueryHead, side: int, path: Path):
    """Write all weights to a new file without changing the training head."""
    origin = Path(origin)
    if not isinstance(head, QueryHead):
        raise TypeError("Expected a VV Query head")
    config = (origin / "config.json").read_bytes()
    _validate(config, head.kind, side)
    with stage_outputs(checkpoint=path) as staged:
        detector = QueryDetector(source.load_source(origin, "cpu"), head, side)
        state = {
            key: value.detach().to(device="cpu", copy=True).contiguous()
            for key, value in detector.state_dict().items()
        }
        record = {
            "format": FORMAT,
            "origin_sha256": source.WEIGHTS,
            "config": config,
            "kind": head.kind,
            "side": side,
            "category_ids": source.IDS,
            "state": state,
            "sha256": _fingerprint(state, head.kind, side),
        }
        torch.save(record, staged["checkpoint"])
        # Publish only a checkpoint accepted by the standalone loader.
        load(staged["checkpoint"], "cpu")


def load(path: Path, device="cpu"):
    """Restore a VV Query detector offline from tensors and checked metadata."""
    record = torch.load(path, map_location="cpu", weights_only=True)
    if (
        type(record) is not dict
        or record.get("format") != FORMAT
        or record.get("origin_sha256") != source.WEIGHTS
        or record.get("category_ids") != source.IDS
        or type(record.get("state")) is not dict
    ):
        raise ValueError("Invalid VV Query checkpoint")
    config, kind, side = (record.get(k) for k in ("config", "kind", "side"))
    _validate(config, kind, side)

    from transformers import DFineConfig, DFineForObjectDetection

    # Construct only from the verified config. Remove donor heads before
    # matching any weight keys. No source directory or model hub is consulted.
    with torch.random.fork_rng(devices=[]):
        core = DFineForObjectDetection(DFineConfig.from_dict(json.loads(config))).model
        detector = QueryDetector(core, QueryHead(kind), side)
    state = record["state"]
    expected = detector.state_dict()
    if state.keys() != expected.keys():
        raise ValueError("Mismatched VV Query state keys")
    for key, ref in expected.items():
        value = state[key]
        if (
            type(value) is not torch.Tensor
            or value.layout != torch.strided
            or value.device.type != "cpu"
            or value.dtype != ref.dtype
            or value.shape != ref.shape
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid VV Query tensor {key}")
    if _fingerprint(state, kind, side) != record.get("sha256"):
        raise ValueError("Changed VV Query weights or metadata")
    detector.load_state_dict(state, strict=True)
    return detector.eval().requires_grad_(False).to(device)
