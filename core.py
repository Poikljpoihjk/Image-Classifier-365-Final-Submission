from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch
import torch.nn.functional as F

VIEW_NAMES = ("original", "autocontrast", "median")
METHOD_NAMES = ("original", "autocontrast", "median", "equal_average", "entropy_weighted")


def make_views(image: Image.Image) -> tuple[Image.Image, Image.Image, Image.Image]:
    rgb = image.convert("RGB")
    return (
        rgb,
        ImageOps.autocontrast(rgb),
        rgb.filter(ImageFilter.MedianFilter(size=3)),
    )


def combine_probabilities(probabilities: torch.Tensor, tau: float = 1.0):
    if probabilities.ndim != 3 or probabilities.shape[1] != 3:
        raise ValueError("probabilities must have shape [batch, 3, class_count]")
    if tau <= 0:
        raise ValueError("tau must be positive")
    if not torch.isfinite(probabilities).all():
        raise ValueError("probabilities contain non-finite values")
    if torch.any(probabilities < 0):
        raise ValueError("probabilities must be nonnegative")
    if not torch.allclose(probabilities.sum(dim=-1), torch.ones_like(probabilities[..., 0]), atol=1e-4):
        raise ValueError("probabilities must sum to one over classes")

    # The 0 * log(0) limit is zero. clamp_min prevents log(0) in float math.
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    weights = F.softmax(-entropy / tau, dim=1)
    weighted = (weights.unsqueeze(-1) * probabilities).sum(dim=1)
    uniform = probabilities.mean(dim=1)
    return weighted, weights, entropy, uniform


@dataclass
class FrozenCLIP:
    model: torch.nn.Module
    preprocess: object
    tokenizer: object
    device: torch.device
    class_names: list[str]
    text_features: torch.Tensor

    @classmethod
    def load(cls, class_names: Sequence[str], model_name: str = "ViT-B-32-quickgelu",
             pretrained: str = "openai", device: str = "auto") -> "FrozenCLIP":
        try:
            import open_clip
        except ImportError as exc:
            raise RuntimeError("Please install requirements.txt (open_clip_torch is missing).") from exc

        actual_device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                                     "cpu" if device == "auto" else device)
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        model.to(actual_device).eval().requires_grad_(False)
        tokenizer = open_clip.get_tokenizer(model_name)
        prompts = [f"a photo of a {name.replace('_', ' ')}." for name in class_names]
        with torch.inference_mode():
            text_tokens = tokenizer(prompts).to(actual_device)
            text_features = F.normalize(model.encode_text(text_tokens).float(), dim=-1)
        return cls(model, preprocess, tokenizer, actual_device, list(class_names), text_features)

    @torch.inference_mode()
    def class_probabilities(self, batch_views: torch.Tensor,
                            class_temperature: float = 1.0) -> torch.Tensor:
        if class_temperature <= 0:
            raise ValueError("class_temperature must be positive")
        if batch_views.ndim != 5 or batch_views.shape[1] != 3:
            raise ValueError("batch_views must have shape [batch, 3, channels, height, width]")
        n, views, c, h, w = batch_views.shape
        flat = batch_views.reshape(n * views, c, h, w).to(self.device)
        embeddings = F.normalize(self.model.encode_image(flat).float(), dim=-1)
        logits = self.model.logit_scale.exp().float() * (embeddings @ self.text_features.T)
        return F.softmax(logits / class_temperature, dim=-1).reshape(n, views, -1)

    @torch.inference_mode()
    def original_probabilities(self, batch_images: torch.Tensor, class_temperature: float = 1.0):
        embeddings = F.normalize(self.model.encode_image(batch_images.to(self.device)).float(), dim=-1)
        logits = self.model.logit_scale.exp().float() * (embeddings @ self.text_features.T)
        return F.softmax(logits / class_temperature, dim=-1)

    def prepare(self, images: Sequence[Image.Image]) -> torch.Tensor:
        per_image = [torch.stack([self.preprocess(v) for v in make_views(image)], dim=0)
                     for image in images]
        return torch.stack(per_image)


def predicted_class_indices(probabilities: torch.Tensor, tau: float = 1.0):
    weighted, weights, entropies, equal = combine_probabilities(probabilities, tau)
    result = {name: probabilities[:, i].argmax(dim=-1) for i, name in enumerate(VIEW_NAMES)}
    result["equal_average"] = equal.argmax(dim=-1)
    result["entropy_weighted"] = weighted.argmax(dim=-1)
    return result, weights, entropies, weighted, equal


def image_array_to_pil(x: np.ndarray) -> Image.Image:
    return Image.fromarray(np.asarray(x, dtype=np.uint8), mode="RGB")
