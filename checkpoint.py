"""Restricted loading for the published episode-52000 policy."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

CHECKPOINT = Path(__file__).parent / "models" / "checkpoint_52000.pth"
SHA256 = "9a78021b83097d9a2ffd3396060631416222e5f77dedb710f3fea1ea4f3c0112"


def read_checkpoint(path=CHECKPOINT):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() == SHA256:
        # The known file includes training-history lists of NumPy float64 scalars.
        with torch.serialization.safe_globals(
            [np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]
        ):
            return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
