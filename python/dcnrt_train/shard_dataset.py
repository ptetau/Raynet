"""Zero-copy byte-shuffled zstd .dcnrt shard decoder for PyTorch."""

import json
import struct
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import torch
import zstandard as zstd


SHARD_MAGIC = b"DCNRT02\x00"


def _unshuffle(buf: bytes, elem_size: int) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=np.uint8)
    return arr.reshape(elem_size, -1).T.copy()


def load_shard_clip(path: str | Path) -> Dict[str, Any]:
    decompressor = zstd.ZstdDecompressor()
    with open(path, "rb") as f:
        data = f.read()

    pos = 0
    magic, ver, num_frames, width_t, height_t, scale, low_spp, high_spp = struct.unpack_from(
        "<8s7I", data, pos
    )
    pos += 36
    assert magic == SHARD_MAGIC, f"Invalid shard magic: {magic!r}"

    frames: List[Dict[str, Any]] = []
    for _ in range(num_frames):
        (man_len,) = struct.unpack_from("<I", data, pos)
        pos += 4
        manifest = json.loads(data[pos : pos + man_len].decode("utf-8"))
        pos += man_len

        (num_planes,) = struct.unpack_from("<I", data, pos)
        pos += 4

        planes: Dict[str, np.ndarray] = {}
        for _ in range(num_planes):
            (name_len,) = struct.unpack_from("<I", data, pos)
            pos += 4
            name = data[pos : pos + name_len].decode("utf-8")
            pos += name_len

            dtype_code, channels, height, width, elem_size = struct.unpack_from("<BBHHB", data, pos)
            pos += 7
            (comp_len,) = struct.unpack_from("<I", data, pos)
            pos += 4
            comp = data[pos : pos + comp_len]
            pos += comp_len

            raw_expected = width * height * channels * elem_size
            decomp = decompressor.decompress(comp, max_output_size=raw_expected + 64)
            raw = _unshuffle(decomp, elem_size)

            if dtype_code == 0:
                np_dt = np.float16
            elif dtype_code == 1:
                np_dt = np.float32
            elif dtype_code == 2:
                np_dt = np.uint32
            else:
                np_dt = np.uint16

            arr = raw.view(np_dt).reshape(height, width, channels)
            if np_dt == np.float16:
                arr = arr.astype(np.float32)
            planes[name] = arr

        frames.append({"manifest": manifest, "planes": planes})

    return {
        "version": ver,
        "width_t": width_t,
        "height_t": height_t,
        "scale": scale,
        "low_spp": low_spp,
        "high_spp": high_spp,
        "frames": frames,
    }


def clip_to_tensors(clip: Dict[str, Any], device: torch.device | str = "cpu") -> List[Dict[str, Any]]:
    """Converts loaded shard clip into PyTorch CHW float tensors per frame."""
    out = []
    for fr in clip["frames"]:
        p = fr["planes"]
        man = fr["manifest"]

        def chw(key: str) -> torch.Tensor:
            return torch.from_numpy(p[key]).permute(2, 0, 1).contiguous().to(device=device, dtype=torch.float32)

        mat_u32 = torch.from_numpy(p["material_entity_id"][..., 0].astype(np.int64)).to(device)
        dis_u16 = torch.from_numpy(p["disocclusion_flags_mask"][..., 0].astype(np.int64)).to(device)

        max_flux_delta = 0.0
        for l in man.get("lights", []):
            max_flux_delta = max(max_flux_delta, abs(float(l.get("flux_delta_ratio", 0.0))))

        exp_s = float(man["exposure"]["exposure_scale"])
        exp_prev = float(man["exposure"]["prev_exposure_scale"])
        exp_ratio_diff = float(np.clip((exp_s - exp_prev) / max(exp_prev, 1e-6), -2.0, 2.0))

        cond = torch.tensor(
            [
                float(man["illumination_step_score"]),
                float(np.clip(max_flux_delta, 0.0, 2.0)),
                exp_ratio_diff,
                float(man["timing"]["shutter_open_ratio"]),
                float(man["camera"]["jitter_px"][0]),
                float(man["camera"]["jitter_px"][1]),
            ],
            dtype=torch.float32,
            device=device,
        )

        out.append(
            {
                "manifest": man,
                "cond": cond,
                "rgb_diff_low": chw("rgb_diff_low"),
                "rgb_spec_low": chw("rgb_spec_low"),
                "rgb_diff_high": chw("rgb_diff_high"),
                "rgb_spec_high": chw("rgb_spec_high"),
                "albedo_diff": chw("albedo_diff"),
                "spec_f0": chw("spec_f0"),
                "normal_oct_rough": chw("normal_oct_rough"),
                "depth_linear_grad": chw("depth_linear_grad"),
                "mv_backward": chw("mv_backward"),
                "mv_virtual_spec_conf": chw("mv_virtual_spec_conf"),
                "flags": (mat_u32 & 0xF),
                "entity_id": (mat_u32 >> 12),
                "disocc_conf": ((dis_u16 >> 8) & 0xFF).float() / 255.0,
                "phase_xy": tuple(man["resolution"]["subpixel_phase_xy"]),
                "exposure_scale": exp_s,
                "hard_cut": bool(man["hard_cut_reset"]),
            }
        )
    return out
