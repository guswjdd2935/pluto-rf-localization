from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import requests
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
ASSETS = HERE / "models"
REPOSITORIES = {
    "wavesfm": ("ahmedaboulfo/wavesfm", "wavesfm-v1p0.pth"),
    "lwm": ("wi-lab/lwm-v1.1", "models/model.pth"),
    "wifo": ("liuboxun/WiFo", "wifo_tiny.pkl"),
}


def download_assets():
    ASSETS.mkdir(parents=True, exist_ok=True)
    archive = ASSETS / "sources.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            manifest = json.loads(z.read("provenance.json"))
        if all(
            (ASSETS / f"{name}.pt").exists()
            and hashlib.sha256((ASSETS / f"{name}.pt").read_bytes()).hexdigest()
            == item["sha256"]
            for name, item in manifest["weights"].items()
        ):
            return manifest
    session = requests.Session()
    session.headers["User-Agent"] = "Pluto-CSI-research/1.0"

    def get(url):
        response = session.get(url, timeout=120)
        response.raise_for_status()
        return response.content

    manifest = {"weights": {}, "source_revisions": {}}
    sources = {}
    for name, (repo, filename) in REPOSITORIES.items():
        revision = json.loads(get(f"https://huggingface.co/api/models/{repo}"))["sha"]
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        path = ASSETS / f"{name}.pt"
        data = get(url)
        path.write_bytes(data)
        manifest["weights"][name] = dict(
            repository=repo,
            revision=revision,
            file=filename,
            url=url,
            bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
        )
        print(f"Downloaded {name}: {len(data) / 1e6:.2f} MB", flush=True)
        if name == "lwm":
            for file in (
                "lwm_model.py",
                "input_preprocess.py",
                "inference.py",
                "README.md",
            ):
                sources[f"lwm/{file}"] = get(
                    f"https://huggingface.co/{repo}/resolve/{revision}/{file}"
                )
    for name, repo, files in (
        (
            "wavesfm",
            "AhmedTarek62/wavesfm",
            ("models_vit.py", "pos_embed.py", "README.md", "data.py"),
        ),
        (
            "wifo",
            "PKU-PCNI/WiFo",
            ("src/model.py", "src/Embed.py", "src/mask_strategy.py", "README.md"),
        ),
    ):
        revision = json.loads(get(f"https://api.github.com/repos/{repo}/commits/main"))[
            "sha"
        ]
        manifest["source_revisions"][name] = dict(repository=repo, revision=revision)
        for file in files:
            sources[f"{name}/{Path(file).name}"] = get(
                f"https://raw.githubusercontent.com/{repo}/{revision}/{file}"
            )
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in sources.items():
            z.writestr(name, data)
        z.writestr("provenance.json", json.dumps(manifest, indent=2))
    return manifest


def load_state(name, device):
    with zipfile.ZipFile(ASSETS / "sources.zip") as archive:
        manifest = json.loads(archive.read("provenance.json"))
    path = ASSETS / f"{name}.pt"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != manifest["weights"][name]["sha256"]
    ):
        raise ValueError(f"Checkpoint checksum differs: {name}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    saved = saved.get("model", saved.get("state_dict", saved))
    return {
        key.removeprefix("module."): value.to(device) for key, value in saved.items()
    }


def transformer_blocks(x, state, separate=False):
    def linear(value, prefix):
        return F.linear(value, state[prefix + ".weight"], state.get(prefix + ".bias"))

    def norm(value, prefix):
        return F.layer_norm(
            value,
            (value.shape[-1],),
            state[prefix + ".weight"],
            state[prefix + ".bias"],
            eps=1e-6 if separate or prefix == "norm" else 1e-5,
        )

    depth = len({key.split(".")[1] for key in state if key.startswith("blocks.")})
    for index in range(depth):
        prefix = f"blocks.{index}"
        y = norm(x, prefix + ".norm1")
        if separate:
            q, k, v = [linear(y, prefix + ".attn." + part) for part in ("q", "k", "v")]
            q, k, v = [
                part.reshape(part.shape[0], part.shape[1], 8, -1).transpose(1, 2)
                for part in (q, k, v)
            ]
        else:
            qkv = linear(y, prefix + ".attn.qkv")
            q, k, v = (
                qkv.reshape(y.shape[0], y.shape[1], 3, 8, -1)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape)
        x = x + linear(y, prefix + ".attn.proj")
        y = linear(
            F.gelu(linear(norm(x, prefix + ".norm2"), prefix + ".mlp.fc1")),
            prefix + ".mlp.fc2",
        )
        x = x + y
    return norm(x, "norm")


def sincos(positions, width):
    omega = 1.0 / (
        10000
        ** (torch.arange(width // 2, device=positions.device).float() / (width / 2))
    )
    angle = positions.reshape(-1, 1).float() * omega
    return torch.cat([angle.sin(), angle.cos()], dim=1)


def official_lwm(device):
    with zipfile.ZipFile(ASSETS / "sources.zip") as archive:
        code = archive.read("lwm/lwm_model.py").decode("utf-8")
    namespace = {"__name__": "official_lwm"}
    exec(compile(code, "sources.zip/lwm/lwm_model.py", "exec"), namespace)
    model = namespace["lwm"]().to(device)
    model.load_state_dict(load_state("lwm", device), strict=True)
    return model.eval().requires_grad_(False)


def rms_align(channel):
    scale = np.maximum(
        np.sqrt(np.mean(abs(channel) ** 2, axis=-1, keepdims=True)), 1e-12
    )
    phase = np.angle(channel.mean(axis=-1, keepdims=True))
    return channel * np.exp(-1j * phase) / scale


def encode_waves(channel, state, log_mean, log_std):
    amplitude = torch.log(channel.abs().clamp_min(1e-12))
    image = ((amplitude - log_mean) / log_std).unsqueeze(1)
    image = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)
    key = "vis_patch_embed.0.proj"
    if key + ".weight" not in state:
        key = "vis_patch_embed.proj"
    x = (
        F.conv2d(image, state[key + ".weight"], state[key + ".bias"], stride=16)
        .flatten(2)
        .transpose(1, 2)
    )
    x = x + state["vis_pos_embed"][:, 1:]
    x = torch.cat([state["cls_token"].expand(len(x), -1, -1), x], dim=1)
    if "mod_ln_scale.vision" in state:
        x = x * state["mod_ln_scale.vision"] + state["mod_ln_bias.vision"]
    return transformer_blocks(x, state)[:, 0]


def encode_wifo(channel, state):
    x = torch.stack([channel.real, channel.imag], dim=1).unsqueeze(3)
    x = F.pad(x, (0, 0, 0, 3))
    prefix = "Embedding.value_embedding.tokenConv"
    x = F.conv3d(
        x, state[prefix + ".weight"], state[prefix + ".bias"], stride=(4, 4, 4)
    )
    times, antennas, frequencies = x.shape[2:]
    tt, aa, ff = torch.meshgrid(
        torch.arange(times, device=x.device),
        torch.arange(antennas, device=x.device),
        torch.arange(frequencies, device=x.device),
        indexing="ij",
    )
    position = torch.cat([sincos(tt, 22), sincos(aa, 22), sincos(ff, 20)], dim=1)
    x = x.flatten(2).transpose(1, 2) + position
    return transformer_blocks(x, state, separate=True).mean(dim=1)


def encode_lwm(channel, model):
    batch, times, tones = channel.shape
    x = channel.reshape(batch * times, 1, tones)
    x = F.pad(x, (0, 0, 0, 3))
    x = torch.view_as_real(x).reshape(batch * times, 1, 4, tones // 4, 4, 2)
    tokens = x.permute(0, 1, 3, 2, 4, 5).reshape(batch * times, tones // 4, 32)
    cls = torch.full((batch * times, 1, 32), 0.2, device=x.device)
    z = model(torch.cat([cls, tokens], dim=1))[0][:, 0].reshape(batch, times, -1)
    return torch.cat([z.mean(dim=1), z.std(dim=1, correction=0)], dim=1)


def extract_features(data, device="cuda", batch_size=4):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Use the khj Python environment with CUDA PyTorch")
    torch.set_num_threads(4)
    metadata = data["metadata"]
    valid = metadata.status.eq("ok").to_numpy()
    train = valid & metadata.split.eq("train").to_numpy()
    raw = data["csi"].copy()
    for index, row in metadata.iterrows():
        count = int(row.used_bursts)
        if count and count < raw.shape[1]:
            raw[index, count:] = raw[index, count - 1]
    log_amplitude = np.log(np.maximum(abs(raw[train]), 1e-12))
    log_mean, log_std = float(log_amplitude.mean()), max(
        float(log_amplitude.std()), 1e-6
    )
    aligned = rms_align(raw)
    embeddings = {}
    with torch.inference_mode():
        for name in ("wavesfm", "lwm", "wifo"):
            state = load_state(name, device) if name != "lwm" else None
            model = official_lwm(device) if name == "lwm" else None
            batches = []
            ids = np.flatnonzero(valid)
            for start in range(0, len(ids), batch_size):
                selected = ids[start : start + batch_size]
                values = raw[selected] if name == "wavesfm" else aligned[selected]
                channel = torch.as_tensor(values, device=device)
                if name == "wavesfm":
                    z = encode_waves(channel, state, log_mean, log_std)
                elif name == "lwm":
                    z = encode_lwm(channel, model)
                else:
                    z = encode_wifo(channel, state)
                batches.append(z.cpu().numpy())
                if (start // batch_size) % 25 == 0:
                    print(
                        f"GPU embeddings {name}: {min(start + batch_size, len(ids))}/{len(ids)}",
                        flush=True,
                    )
            values = np.concatenate(batches)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite embeddings: {name}")
            embedding = np.full((len(raw), values.shape[1]), np.nan, dtype=np.float32)
            embedding[ids] = values
            embeddings[name] = embedding
            del state, model
            if device == "cuda":
                torch.cuda.empty_cache()
    return embeddings, dict(
        log_amplitude_train_mean=log_mean, log_amplitude_train_std=log_std
    )
