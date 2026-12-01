"""Package the evaluated LWM encoder and its count and occupancy heads for standalone playback."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_foundation import PEOPLE, PRE, ROOT, SEEDS, labels, load_data, new_head, official_lwm, train_head


class ScaledHead(nn.Module):
    def __init__(self, net, state, mean, scale):
        super().__init__()
        self.net = net
        self.net.load_state_dict(state)
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("scale", torch.as_tensor(scale))

    def forward(self, features):
        return self.net(((features - self.mean)/self.scale).clamp(-12, 12))


class DemoLWM(nn.Module):
    def __init__(self, encoder, counts, zones):
        super().__init__()
        self.embedding = encoder.embedding
        self.layers = encoder.layers
        self.register_buffer("positions", torch.arange(65))
        self.counts = nn.ModuleList(counts)
        self.zones = nn.ModuleList(zones)

    def forward(self, channels, stats):
        # Two inputs (count CSI and location profile), each with 32 times and 256 tones.
        x = F.pad(channels.reshape(64, 1, 256), (0, 0, 0, 3))
        tokens = torch.view_as_real(x).reshape(64, 1, 4, 64, 4, 2).permute(0, 1, 3, 2, 4, 5).reshape(64, 64, 32)
        tokens = torch.cat((tokens.new_full((64, 1, 32), .2), tokens), 1)
        x = self.embedding.norm(self.embedding.proj(tokens) + self.embedding.pos_embed(self.positions))
        for layer in self.layers:
            x, _ = layer(x)
        cls = x[:, 0].reshape(2, 32, -1)
        embedding = torch.cat((cls.mean(1), cls.std(1, correction=0)), 1)
        location = torch.cat((embedding[1], stats))
        counts = torch.stack([h(embedding[0]).softmax(0) for h in self.counts]).mean(0)
        zones = torch.stack([h(location).sigmoid() for h in self.zones]).mean(0)
        return counts, zones


def main():
    torch.set_num_threads(4)
    saved = torch.load(PEOPLE/"count_heads.pt", map_location="cpu", weights_only=True)["models"]["lwm"]
    assert saved["variant"] == "embedding"
    counts = [ScaledHead(new_head(s["input_width"]), s["state"], s["mean"], s["scale"]) for s in saved["seeds"]]
    meta = load_data()["metadata"]
    valid = meta.status.eq("ok")
    fit = valid & meta.split.isin(["train", "val"])
    target, _, _ = labels(meta[fit].reset_index(drop=True))
    split = meta[fit].split.to_numpy()
    with np.load(PRE/"foundation_all_burst_embeddings.npz") as f:
        values = np.c_[f["amplitude_mean_lwm"][fit], f["stats"][fit]]
    train = values[split == "train"]
    mean, scale = train.mean(0), np.maximum(train.std(0), 1e-5)
    zones, reference = [], []
    for seed in SEEDS:
        probability, chosen = train_head(values, target, split, seed)
        reference.append(probability[split == "val"])
        net = nn.Sequential(nn.Linear(values.shape[1], 128), nn.GELU(), nn.Dropout(.2), nn.Linear(128, 9))
        zones.append(ScaledHead(net, chosen["state"], mean, scale))
    with np.load(PRE/"foundation_location_probabilities.npz") as f:
        expected = f["lwm__amplitude_mean__embedding_plus_all_burst_stats"][meta[valid].split.eq("val")]
    np.testing.assert_allclose(np.mean(reference, axis=0), expected, atol=1e-4, rtol=1e-4)
    net = DemoLWM(official_lwm("cpu"), counts, zones).eval()
    example = (torch.zeros((2, 32, 256), dtype=torch.complex64), torch.zeros(72))
    with torch.inference_mode():
        traced = torch.jit.trace(net, example)
        traced.save(str(ROOT/"model"/"lwm_demo.pt"))


if __name__ == "__main__":
    main()
