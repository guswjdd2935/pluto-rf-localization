from pathlib import Path
import ast
import hashlib
import io
import json
import sys
import zipfile

import requests
import torch
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
NAMES = (
    "CNN_Lite",
    "DepthwiseCNN",
    "TCN",
    "ResNet1D18",
    "Transformer_Small",
    "Transformer_Large",
    "PatchTST_Adapted",
    "iTransformer_Adapted",
    "ConvNeXtV2_Tiny",
    "Mantis_2026",
)
REFERENCES = {
    "ResNet1D18": "https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py",
    "DepthwiseCNN": "https://arxiv.org/abs/1704.04861",
    "TCN": "https://github.com/locuslab/TCN",
    "PatchTST_Adapted": "https://github.com/yuqinie98/PatchTST",
    "iTransformer_Adapted": "https://github.com/thuml/iTransformer",
    "ConvNeXtV2_Tiny": "https://github.com/facebookresearch/ConvNeXt-V2",
    "Mantis_2026": "https://proceedings.mlr.press/v306/feofanov26a.html",
}


def prepare_reference():
    path = HERE / "sources.zip"
    if path.exists():
        return path
    session = requests.Session()

    def get(url):
        r = session.get(url, timeout=45)
        r.raise_for_status()
        return r.content

    manifest, files = {}, {}
    for key, repo, prefix, paths in (
        (
            "mantis",
            "vfeofanov/mantis",
            "src/mantis/",
            [
                "architecture/version1.py",
                "architecture/tokgen_utils/convolution.py",
                "architecture/tokgen_utils/encoders.py",
                "architecture/transformer_v1_utils/positional_encoding.py",
                "architecture/transformer_v1_utils/transformer.py",
            ],
        ),
        (
            "convnext",
            "facebookresearch/ConvNeXt-V2",
            "",
            ["models/convnextv2.py", "models/utils.py"],
        ),
    ):
        revision = json.loads(get(f"https://api.github.com/repos/{repo}/commits/main"))[
            "sha"
        ]
        manifest[key] = dict(repository=repo, revision=revision)
        for item in paths:
            local = (
                ("dl_mantis/" + item)
                if key == "mantis"
                else "reference/convnext/" + item
            )
            files[local] = get(
                f"https://raw.githubusercontent.com/{repo}/{revision}/{prefix}{item}"
            )
        files[f"reference/{key}_LICENSE"] = get(
            f"https://raw.githubusercontent.com/{repo}/{revision}/LICENSE"
        )
    for name in (
        "dl_mantis/__init__.py",
        "dl_mantis/architecture/__init__.py",
        "dl_mantis/architecture/tokgen_utils/__init__.py",
        "dl_mantis/architecture/transformer_v1_utils/__init__.py",
    ):
        files[name] = b""
    package = json.loads(get("https://pypi.org/pypi/einops/0.8.1/json"))
    wheel = next(item for item in package["urls"] if item["filename"].endswith(".whl"))
    binary = get(wheel["url"])
    if hashlib.sha256(binary).hexdigest() != wheel["digests"]["sha256"]:
        raise ValueError("einops wheel checksum mismatch")
    manifest["einops"] = dict(
        version="0.8.1", sha256=wheel["digests"]["sha256"], url=wheel["url"]
    )
    with zipfile.ZipFile(io.BytesIO(binary)) as z:
        for name in z.namelist():
            if name.startswith("einops/") and name.endswith(".py"):
                files[name] = z.read(name)
            elif name.endswith("LICENSE"):
                files["reference/einops_LICENSE"] = z.read(name)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(name, content)
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
    return path


class Classifier(nn.Module):
    def __init__(self, backbone, width, outputs=4):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(width + 72, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, outputs)
        )

    def forward(self, image, statistics):
        return self.head(torch.cat([self.backbone(image), statistics], dim=1))


def spectral(image):
    x = image[:, 0]
    return torch.stack([x.mean(dim=1), x.std(dim=1, correction=0)], dim=1)


class SpectralCNN(nn.Module):
    def __init__(self, depthwise=False):
        super().__init__()
        layers = []
        inputs = 2
        for width in (24, 48, 96):
            if depthwise:
                layers.extend(
                    [
                        nn.Conv1d(inputs, inputs, 7, padding=3, groups=inputs),
                        nn.Conv1d(inputs, width, 1),
                    ]
                )
            else:
                layers.append(nn.Conv1d(inputs, width, 7, padding=3))
            layers.extend([nn.GroupNorm(4, width), nn.GELU(), nn.AvgPool1d(2)])
            inputs = width
        self.net = nn.Sequential(*layers)

    def forward(self, image):
        return self.net(spectral(image)).mean(dim=-1)


class Residual1D(nn.Module):
    def __init__(self, inputs, width, stride=1, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(
                inputs, width, 3, stride, dilation, dilation=dilation, bias=False
            ),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(8, width),
        )
        self.skip = (
            nn.Identity()
            if inputs == width and stride == 1
            else nn.Conv1d(inputs, width, 1, stride)
        )

    def forward(self, x):
        return F.gelu(self.net(x) + self.skip(x))


class ConvSequence(nn.Module):
    def __init__(self, temporal=False):
        super().__init__()
        self.temporal = temporal
        self.stem = nn.Conv1d(32 if temporal else 2, 64, 3, padding=1)
        if temporal:
            self.net = nn.Sequential(
                *[Residual1D(64, 64, dilation=2**i) for i in range(4)]
            )
        else:
            self.net = nn.Sequential(
                Residual1D(64, 64),
                Residual1D(64, 64),
                Residual1D(64, 128, 2),
                Residual1D(128, 128),
                Residual1D(128, 256, 2),
                Residual1D(256, 256),
                Residual1D(256, 512, 2),
                Residual1D(512, 512),
            )

    def forward(self, image):
        if self.temporal:
            x = image[:, 0].reshape(len(image), 32, 32, 8).mean(dim=-1).transpose(1, 2)
        else:
            x = spectral(image)
        return self.net(self.stem(x)).mean(dim=-1)


def encoder(width, depth, heads):
    layers = [
        nn.TransformerEncoderLayer(
            width,
            heads,
            dim_feedforward=4 * width,
            dropout=0.2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        for _ in range(depth)
    ]
    return nn.Sequential(*layers, nn.LayerNorm(width))


class AttentionSequence(nn.Module):
    def __init__(self, mode="temporal", width=64, depth=2, heads=4):
        super().__init__()
        self.mode = mode
        self.projection = nn.Linear(
            4 if mode == "patch" else (32 if mode == "inverted" else 256), width
        )
        self.position = nn.Parameter(
            torch.randn(
                1, 8 if mode == "patch" else (64 if mode == "inverted" else 32), width
            )
            * 0.02
        )
        self.encoder = encoder(width, depth, heads)

    def forward(self, image):
        x = image[:, 0]
        if self.mode == "patch":
            x = x.reshape(len(x), 32, 32, 8).mean(dim=-1).transpose(1, 2)
            x = x.unfold(-1, 4, 4).reshape(len(x) * 32, 8, 4)
            x = self.encoder(self.projection(x) + self.position).mean(dim=1)
            return x.reshape(len(image), -1)
        if self.mode == "inverted":
            x = x.reshape(len(x), 32, 64, 4).mean(dim=-1).transpose(1, 2)
        x = self.encoder(self.projection(x) + self.position)
        return torch.cat([x.mean(dim=1), x.std(dim=1, correction=0)], dim=1)


class ChannelsFirstNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNextBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.depthwise = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.up = nn.Linear(width, 4 * width)
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, 4 * width))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, 4 * width))
        self.down = nn.Linear(4 * width, width)

    def forward(self, x):
        y = F.gelu(self.up(self.norm(self.depthwise(x).permute(0, 2, 3, 1))))
        response = torch.linalg.vector_norm(
            y.float(), ord=2, dim=(1, 2), keepdim=True
        ).to(y.dtype)
        y = (
            y
            + self.gamma * (y * response / (response.mean(dim=-1, keepdim=True) + 1e-6))
            + self.beta
        )
        return x + self.down(y).permute(0, 3, 1, 2)


class ConvNextTiny(nn.Module):
    def __init__(self):
        super().__init__()
        widths, depths = (96, 192, 384, 768), (3, 3, 9, 3)
        self.stem = nn.Sequential(nn.Conv2d(1, 96, 4, 4), ChannelsFirstNorm(96))
        self.stages = nn.ModuleList()
        for index, (width, depth) in enumerate(zip(widths, depths)):
            down = (
                nn.Identity()
                if index == 0
                else nn.Sequential(
                    ChannelsFirstNorm(widths[index - 1]),
                    nn.Conv2d(widths[index - 1], width, 2, 2),
                )
            )
            self.stages.append(
                nn.Sequential(down, *[ConvNextBlock(width) for _ in range(depth)])
            )
        self.norm = nn.LayerNorm(768, eps=1e-6)

    def forward(self, image):
        x = self.stem(image)
        for stage in self.stages:
            x = stage(x)
        return self.norm(x.mean(dim=(2, 3)))


class UNetBlock(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(8, outputs),
            nn.GELU(),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(8, outputs),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class UNetCSI(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = UNetBlock(1, 32)
        self.enc2 = UNetBlock(32, 64)
        self.enc3 = UNetBlock(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = UNetBlock(128, 192)
        self.up3 = nn.ConvTranspose2d(192, 128, 2, stride=2)
        self.dec3 = UNetBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = UNetBlock(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = UNetBlock(64, 32)
        self.projection = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 128), nn.GELU()
        )

    def forward(self, image):
        x1 = self.enc1(image)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x = self.bottleneck(self.pool(x3))
        x = self.dec3(torch.cat([self.up3(x), x3], dim=1))
        x = self.dec2(torch.cat([self.up2(x), x2], dim=1))
        x = self.dec1(torch.cat([self.up1(x), x1], dim=1))
        return self.projection(x)


class MantisCSI(nn.Module):
    def __init__(self):
        super().__init__()
        path = prepare_reference()
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
        with zipfile.ZipFile(path) as archive:
            source = ast.parse(
                archive.read("dl_mantis/architecture/version1.py").decode("utf-8")
            )
        source.body = [
            node
            for node in source.body
            if not (
                isinstance(node, ast.ImportFrom) and node.module == "huggingface_hub"
            )
        ]
        for node in source.body:
            if isinstance(node, ast.ClassDef) and node.name in ("MantisV1", "Mantis8M"):
                node.bases = [
                    base
                    for base in node.bases
                    if not (
                        isinstance(base, ast.Name) and base.id == "PyTorchModelHubMixin"
                    )
                ]
                node.keywords = []
        namespace = dict(
            __name__="dl_mantis.architecture.version1",
            __package__="dl_mantis.architecture",
        )
        exec(
            compile(ast.fix_missing_locations(source), "sources.zip/MantisV1", "exec"),
            namespace,
        )
        self.model = namespace["MantisV1"](
            seq_len=256, device="cpu", pre_training=False
        )
        self.model.prj = nn.Identity()

    def forward(self, image):
        x = spectral(image)
        embedding = self.model(x.reshape(len(x) * 2, 1, 256))
        return embedding.reshape(len(image), -1)


def build(name, outputs=4):
    if name in ("CNN_Lite", "DepthwiseCNN"):
        return Classifier(SpectralCNN(name == "DepthwiseCNN"), 96, outputs)
    if name == "TCN":
        return Classifier(ConvSequence(True), 64, outputs)
    if name == "ResNet1D18":
        return Classifier(ConvSequence(False), 512, outputs)
    if name == "Transformer_Small":
        return Classifier(AttentionSequence(), 128, outputs)
    if name == "Transformer_Large":
        return Classifier(AttentionSequence(width=256, depth=6, heads=8), 512, outputs)
    if name == "PatchTST_Adapted":
        return Classifier(AttentionSequence("patch", 64, 2, 4), 32 * 64, outputs)
    if name == "iTransformer_Adapted":
        return Classifier(AttentionSequence("inverted", 128, 3, 8), 256, outputs)
    if name == "ConvNeXtV2_Tiny":
        return Classifier(ConvNextTiny(), 768, outputs)
    if name == "UNet_CSI":
        return Classifier(UNetCSI(), 128, outputs)
    if name == "Mantis_2026":
        return Classifier(MantisCSI(), 512, outputs)
    raise KeyError(name)
