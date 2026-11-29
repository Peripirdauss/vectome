# Third-Party Attributions, Upstreams, and Licenses

Vectome is licensed under the **MIT License** (see [`LICENSE`](./LICENSE)), chosen for full compatibility with `visioncortex/vtracer` and all runtime dependencies. Each upstream project, library, model runtime, and algorithm referenced or used by Vectome retains its own copyright and license terms below.

---

## Core Fork Heritage & Optional Enhancement Runtimes

| Component | Upstream / Source | Author / Organization | License | How Vectome Uses It |
| :--- | :--- | :--- | :--- | :--- |
| **VTracer** (`vtracer`) | https://github.com/visioncortex/vtracer | visioncortex / Chris Tsang | MIT (`MIT OR Apache-2.0` upstream repo) | Conceptual ancestor, backward-compatible V1 API surface (`vectome/v1_compat.py`), and `v1_legacy` delegation engine. |
| **Real-ESRGAN** | https://github.com/xinntao/Real-ESRGAN | Xintao Wang et al. | BSD-3-Clause | Optional neural super-resolution backend via `realesrgan-ncnn-vulkan` (`vectome/neural_upscaler.py`) for denoising & edge sharpening when binaries/weights are installed locally. Weights/binaries are **not** bundled in git and remain subject to Real-ESRGAN's BSD-3-Clause license. |
| **resvg-py** | https://github.com/baseplate-admin/resvg-py | baseplate-admin | MIT | Optional fast Python SVG rasterizer binding used in validation & evaluation (`vectome/svg_rasterizer.py`). |
| **resvg** | https://github.com/linebender/resvg | RazrFalcon / Linebender | Apache-2.0 | Underlying Rust SVG rendering library packaged by `resvg-py`. |

---

## Runtime & Quality-Evaluation Python Dependencies

| Package | Upstream / Homepage | License | Role in Vectome |
| :--- | :--- | :--- | :--- |
| **NumPy** | https://numpy.org | BSD-3-Clause | Array processing, LAB/RGB quantization matrices, vectorized geometry. |
| **OpenCV (`opencv-python`)** | https://github.com/opencv/opencv-python | Apache-2.0 | Connected-component analysis, bilateral/morphological filtering, image resizing, fallback rasterization. |
| **Pillow** | https://github.com/python-pillow/Pillow | MIT-CMU | Image decoding and RGBA buffer conversion. |
| **SciPy** | https://scipy.org | BSD-3-Clause | KD-tree spatial lookups, distance transforms, signal/filtering utilities. |
| **scikit-image** | https://scikit-image.org | BSD-3-Clause | Optional perceptual validation metrics (SSIM / boundary evaluation). |
| **scikit-learn** | https://scikit-learn.org | BSD-3-Clause | Optional clustering utilities in quality/evaluation workflows. |
| **FastAPI** | https://github.com/fastapi/fastapi | MIT | HTTP API server (`vectome/api.py`). |
| **Uvicorn** | https://uvicorn.dev | BSD-3-Clause | ASGI server for FastAPI service. |
| **Pydantic** | https://github.com/pydantic/pydantic | MIT | Request/response schema validation in API endpoints. |
| **Starlette** | https://starlette.dev | BSD-3-Clause | ASGI toolkit underlying FastAPI. |
| **python-multipart** | https://github.com/Kludex/python-multipart | Apache-2.0 | Multipart file upload handling in FastAPI. |
| **pytest** *(dev/test)* | https://docs.pytest.org | MIT | Automated test suite (`tests/`). |
| **httpx** *(dev/test)* | https://www.python-httpx.org | BSD-3-Clause | FastAPI TestClient transport. |
| **anyio** *(dev/test)* | https://anyio.readthedocs.io | MIT | Async test/runtime support. |

---

## Algorithmic Reference

- **Schneider Curve Fitting**: `vectome/shape_reconstructor.py` implements recursive chord-length parameterized cubic Bézier fitting following Philip J. Schneider, *"An Algorithm for Automatically Fitting Digitized Curves"*, *Graphics Gems* (Academic Press, 1990).

---

## License Compatibility Summary

Every dependency above uses a permissive open-source license (**MIT**, **BSD-3-Clause**, **Apache-2.0**, or **MIT-CMU**), making **MIT** clean and fully compatible for Vectome while preserving all upstream notices and BSD-3-Clause conditions if optional Real-ESRGAN binaries or model weights are distributed alongside a deployment.
