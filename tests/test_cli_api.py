from __future__ import annotations

import io
import xml.etree.ElementTree as ET

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from vectome.api import app
from vectome.cli import main as cli_main


def test_cli_end_to_end(tmp_path) -> None:
    arr = np.full((64, 64, 4), (255, 255, 255, 255), dtype=np.uint8)
    arr[16:48, 16:48] = (20, 100, 210, 255)
    in_png = tmp_path / "sample.png"
    out_svg = tmp_path / "sample.svg"
    Image.fromarray(arr).save(in_png)

    rc = cli_main([str(in_png), "-o", str(out_svg), "--mode", "clean_flat"])
    assert rc == 0
    assert out_svg.exists()
    ET.fromstring(out_svg.read_text(encoding="utf-8"))


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_modes = client.get("/modes")
    assert r_modes.status_code == 200
    assert r_modes.json()["max_upscale_cap"] == 8

    arr = np.full((64, 64, 4), (255, 255, 255, 255), dtype=np.uint8)
    arr[12:52, 12:52] = (220, 50, 50, 255)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")

    r_trace = client.post(
        "/trace",
        files={"file": ("test.png", buf.getvalue(), "image/png")},
        data={"mode": "clean_flat", "debug": "true"},
    )
    assert r_trace.status_code == 200
    payload = r_trace.json()
    ET.fromstring(payload["svg"])
    assert payload["diagnostics"]["selected_upscale_factor"] <= 8
