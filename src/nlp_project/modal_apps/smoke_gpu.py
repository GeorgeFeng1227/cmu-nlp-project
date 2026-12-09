"""Isolated Modal GPU image and CUDA smoke test."""

from __future__ import annotations

import json

import modal

from nlp_project.modal_apps.common import GPU_IMAGE

app = modal.App("nlp-project-gpu-smoke")


@app.function(image=GPU_IMAGE, gpu="T4", cpu=2.0, memory=8192, timeout=15 * 60)
def gpu_smoke() -> dict[str, object]:
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("Modal GPU smoke function did not receive a CUDA device")
    tensor = torch.arange(16, device="cuda", dtype=torch.float32).reshape(4, 4)
    return {
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "status": "ok",
        "sum": float(tensor.sum().item()),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(gpu_smoke.remote(), indent=2, sort_keys=True))
