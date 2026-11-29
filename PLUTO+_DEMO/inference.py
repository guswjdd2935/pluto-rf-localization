from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import torch

from model.tiny_cnn import BurstCSIModel, encode_csi


@lru_cache(maxsize=4)
def distance_table(count, coordinates):
    """GUI decoder's mean matched distance between each pair of occupied zone sets."""
    states = np.asarray(list(combinations(range(9), count)))
    masks = np.zeros((len(states), 9), dtype=bool)
    masks[np.arange(len(states))[:, None], states] = True
    xy = np.asarray(coordinates)[states]
    costs = np.full((len(states), len(states)), np.inf)
    for order in permutations(range(count)):
        dx = xy[:, None, :, :] - xy[:, list(order), :][None, :, :, :]
        costs = np.minimum(costs, np.linalg.norm(dx, axis=-1).mean(axis=-1))
    return masks, costs


class TinyCNN:
    def __init__(self):
        path = Path(__file__).resolve().parent / "model" / "burst_count_occupancy.pt"
        bundle = torch.load(path, map_location="cpu", weights_only=False)
        if bundle["model_name"] != "single_burst_csi_count_zone":
            raise ValueError("Tiny CNN 가중치를 확인하세요.")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(2)
        self.net = BurstCSIModel().to(self.device).eval()
        self.net.load_state_dict(bundle["state_dict"], strict=True)
        self.mean, self.std = bundle["log_mean"], bundle["log_std"]
        self.coordinates = tuple(map(tuple, bundle["zone_coordinates_m"]))

    @torch.inference_mode()
    def predict(self, csi, fixed_count=None):
        inputs = encode_csi(csi, self.mean, self.std)
        counts, zones = [], []
        for batch in torch.from_numpy(inputs[:, None]).to(self.device).split(32):
            count_logits, zone_logits = self.net(batch)
            counts.append(count_logits.softmax(1).cpu().numpy())
            zones.append(zone_logits.sigmoid().cpu().numpy())
        auto = int(np.concatenate(counts).mean(axis=0).argmax())
        probabilities = np.concatenate(zones).mean(axis=0)
        count = auto if fixed_count is None else fixed_count
        selected = []
        if count:
            masks, costs = distance_table(count, self.coordinates)
            prob = np.clip(probabilities.astype(float), 1e-5, 1-1e-5)
            scores = (masks * np.log(prob / (1-prob))).sum(axis=1) / 0.5
            weight = np.exp(scores - scores.max())
            best = np.argmin((costs * (weight / weight.sum())).sum(axis=1))
            selected = np.flatnonzero(masks[best]).tolist()
        return dict(auto=auto, count=count, zones=[i + 1 for i in selected],
                    xy=[self.coordinates[i] for i in selected], probabilities=probabilities)
