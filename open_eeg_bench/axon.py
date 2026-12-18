import math

from braindecode.models import AXON
from torchaudio.functional import resample


class ArenaAXON(AXON, license="apache-2.0"):
    """AXON with input windows resampled to its pretrained 200 Hz rate."""

    def __init__(self, *, sfreq, n_times, **kwargs):
        if not math.isfinite(sfreq) or sfreq <= 0 or int(sfreq) != sfreq:
            raise ValueError("sfreq must be a positive integer sampling rate")
        super().__init__(sfreq=200, n_times=math.ceil(n_times * 200 / sfreq), **kwargs)
        self._sfreq = sfreq
        self._n_times = n_times

    def encode(self, x):
        if x.shape[-1] != self.n_times:
            raise ValueError("Input length differs from dataset metadata")
        if self.sfreq != 200:
            x = resample(x, int(self.sfreq), 200)
        return super().encode(x)

    def forward(self, x, return_features=False):
        tokens = self.encode(x)
        features = tokens.mean(dim=(1, 2))
        if return_features:
            return {"features": features, "tokens": tokens, "cls_token": None}
        return self.final_layer(features)
