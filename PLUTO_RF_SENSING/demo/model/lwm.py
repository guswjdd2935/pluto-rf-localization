"""Single-window LWM inference with the same two CSI inputs as the benchmark."""
from pathlib import Path

import numpy as np
import torch


def inputs(csi):
    n = len(csi)
    count = csi[np.linspace(0, n-1, min(n, 32)).round().astype(int)]
    count = np.pad(count, ((0, 32-len(count)), (0, 0)), mode="edge")
    amplitude = np.maximum(abs(csi), 1e-12)
    log = np.log(amplitude)
    binned = log if n >= 32 else log[np.linspace(0, n-1, 32).round().astype(int)]
    profile = np.stack([part.mean(0) for part in np.array_split(binned, 32)])
    channels = np.stack([count, np.exp(np.clip(profile, -80, 40)).astype(np.complex64)])
    rms = np.maximum(np.sqrt(np.mean(abs(channels)**2, axis=-1, keepdims=True)), 1e-12)
    phase = np.angle(channels.mean(axis=-1, keepdims=True))
    aligned = channels * np.exp(-1j*phase) / rms
    mean = max(float(amplitude.mean()), 1e-12)
    stats = np.r_[np.quantile(log, [.1, .5, .9]), log.mean(), log.std(), amplitude.std()/mean,
                  np.mean(abs(np.diff(csi[:, :128], axis=1)))/mean,
                  np.mean(abs(np.angle(csi[:, 1:128]*np.conj(csi[:, :127])))),
                  log.mean(0).reshape(32, 8).mean(1), log.std(0).reshape(32, 8).mean(1)]
    return torch.from_numpy(aligned), torch.from_numpy(stats.astype(np.float32))


class LWM:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = torch.jit.load(str(Path(__file__).with_name("lwm_demo.pt")), map_location=self.device).eval()

    @torch.inference_mode()
    def predict(self, csi):
        channels, stats = inputs(csi)
        counts, zones = self.net(channels.to(self.device), stats.to(self.device))
        return {"auto": int(counts.argmax().item()), "probabilities": zones.cpu().numpy()}
