"""Embeds gzipped dcnrt_wasm.wasm and PyTorch reconstructor_v02.bin into compact standalone HD HTML."""

import base64
import gzip
from pathlib import Path
import struct


def main() -> None:
    wasm_path = Path("/home/antigravity/target/wasm32-unknown-unknown/wasm-release/dcnrt_wasm.wasm")
    weights_bin = Path("/home/antigravity/models/reconstructor_v02.bin")
    template_path = Path("/home/antigravity/web/template.html")
    out_path = Path("/home/antigravity/web/index.html")

    wasm_raw = wasm_path.read_bytes()
    wasm_gz_b64 = base64.b64encode(gzip.compress(wasm_raw, compresslevel=9)).decode("ascii")

    w_raw = weights_bin.read_bytes()
    assert len(w_raw) == 4206 * 4, f"Unexpected weights byte length: {len(w_raw)}"
    # Pad to 64 * 17 * 4 floats (RGBA32F texture)
    padded_bytes = w_raw + b"\x00" * (64 * 17 * 16 - len(w_raw))
    weights_gz_b64 = base64.b64encode(gzip.compress(padded_bytes, compresslevel=9)).decode("ascii")

    html = template_path.read_text(encoding="utf-8")
    assert "__DCNRT_WASM_GZ_B64__" in html
    assert "__DCNRT_WEIGHTS_GZ_B64__" in html

    html = html.replace("__DCNRT_WASM_GZ_B64__", wasm_gz_b64).replace(
        "__DCNRT_WEIGHTS_GZ_B64__", weights_gz_b64
    )
    out_path.write_text(html, encoding="utf-8")
    print(
        f"Assembled {out_path} ({len(html)/1024:.1f} KB total | WASM gz={len(wasm_gz_b64)/1024:.1f} KB | Weights gz={len(weights_gz_b64)/1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
