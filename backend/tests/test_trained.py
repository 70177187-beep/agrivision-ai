import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.app.model import Runtime, preprocess

SAMPLE = os.getenv("AGRIVISION_TEST_LEAF")

@pytest.mark.skipif(not SAMPLE, reason="Set AGRIVISION_TEST_LEAF to a genuine held-out leaf image.")
def test_real_onnx_and_grad_cam():
    from backend.app.model import MODEL_DIR
    runtime = Runtime(MODEL_DIR)
    with Image.open(Path(SAMPLE)) as source:
        image = source.convert("RGB")
    logits = runtime.logits(preprocess(image, runtime.meta))
    assert np.isfinite(logits).all()
    heatmap = runtime.explain(image, int(logits.argmax()))
    assert heatmap.size == image.size and np.asarray(heatmap).std() > 0

