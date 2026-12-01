from pathlib import Path

import numpy as np
import torch


class UNetReplay:
    def __init__(self):
        from unet2d import UNet2D

        weights = Path(__file__).resolve().parents[2] / "experiment/final_models/weights/unet2d.pt"
        bundle = torch.load(weights, map_location="cpu", weights_only=False)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.coordinates = tuple(map(tuple, bundle["centers"]))
        self.networks = []
        for state in bundle["branches"]["UNet2D"]:
            model = UNet2D()
            model.load_state_dict(state["weights"])
            self.networks.append(model.to(self.device).eval())

    @torch.inference_mode()
    def predict(self, image):
        if image.shape != (5, 1584) or not np.isfinite(image).all():
            raise ValueError("U-Net2D CSI 입력의 크기 또는 값이 잘못되었습니다.")
        signal = torch.from_numpy(image).unsqueeze(0).to(self.device)
        counts, zones = [], []
        mixed = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=mixed):
            for model in self.networks:
                count, zone = model(signal)
                counts.append(count.float().softmax(1)[0].cpu().numpy())
                zones.append(zone.float().sigmoid()[0].cpu().numpy())
        return dict(auto=int(np.mean(counts, axis=0).argmax()),
                    probabilities=np.mean(zones, axis=0, dtype=np.float64),
                    coordinates=self.coordinates)
