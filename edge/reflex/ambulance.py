"""Zero-shot ambulance scoring of vehicle crops with CLIP."""

import cv2
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

POSITIVE = [
    "a photo of an ambulance",
    "an ambulance van with emergency lights on the roof",
    "a white ambulance with red stripes and a red cross",
    "a Thai ambulance with emergency light bar",
    "an emergency rescue vehicle with flashing lights",
]
NEGATIVE = [
    "a photo of a car",
    "a photo of a white van",
    "a photo of a pickup truck",
    "a photo of a truck",
    "a photo of a bus",
    "a photo of a taxi",
    "a photo of a police car",
    "a photo of a motorcycle",
]


class AmbulanceScorer:
    def __init__(self, model_name, device="cuda"):
        self.device = device
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = CLIPModel.from_pretrained(model_name, dtype=self.dtype).to(device).eval()
        proc = CLIPProcessor.from_pretrained(model_name)
        with torch.inference_mode():
            t = proc(text=POSITIVE + NEGATIVE, return_tensors="pt", padding=True).to(device)
            text = self.model.get_text_features(**t)
            self.text = text / text.norm(dim=-1, keepdim=True)
        self.scale = self.model.logit_scale.exp()
        # CLIP preprocessing (shortest side to S, center crop S x S, normalize) done with cv2 + torch, not the slow
        # PIL processor.
        self.size = self.model.config.vision_config.image_size
        ip = proc.image_processor
        self.mean = torch.tensor(ip.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=device).view(1, 3, 1, 1)

    def _prep(self, crop):
        h, w = crop.shape[:2]
        k = self.size / min(h, w)
        nh, nw = max(self.size, round(h * k)), max(self.size, round(w * k))
        crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        y, x = (nh - self.size) // 2, (nw - self.size) // 2
        return crop[y : y + self.size, x : x + self.size, ::-1]  # BGR -> RGB

    @torch.inference_mode()
    def score(self, frame_bgr, boxes):
        """boxes: list of [x1, y1, x2, y2]. Returns a probability per box that it is an ambulance."""
        if not boxes:
            return []
        batch = np.stack([self._prep(frame_bgr[y1:y2, x1:x2]) for x1, y1, x2, y2 in boxes])
        px = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float().div_(255)
        px = ((px - self.mean) / self.std).to(self.dtype)
        img = self.model.get_image_features(pixel_values=px)
        img = img / img.norm(dim=-1, keepdim=True)
        probs = (self.scale * img @ self.text.T).float().softmax(dim=-1)
        return probs[:, : len(POSITIVE)].sum(dim=-1).cpu().numpy().astype(np.float32).tolist()
