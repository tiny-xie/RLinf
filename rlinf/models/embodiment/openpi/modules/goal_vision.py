# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Independent, trainable goal-image encoders returning Gemma-width patches."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn

DINO_MODELS = {
    "dinov2": "vit_large_patch14_dinov2.lvd142m",
    "dinov3": "vit_large_patch16_dinov3.lvd1689m",
}
ENCODER_IDS = {"pi05_siglip": 1, "dinov2": 2, "dinov3": 3}


class GoalVisionEncoder(nn.Module):
    """Encode a full 224-pixel goal view independently of observation images.

    Inputs use OpenPI's [-1, 1] RGB convention. DINO changes normalization,
    never spatial content, and returns patches without CLS/register tokens.
    Initial weights are loaded separately, only when starting from base weights.
    A full policy checkpoint already contains this module's trained weights.
    """

    def __init__(
        self,
        kind: str,
        reference_siglip: nn.Module,
        output_width: int,
        weights_path: str,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if kind not in ENCODER_IDS:
            raise ValueError(f"Unknown independent goal encoder: {kind!r}")
        self.kind = kind
        self.weights_path = weights_path
        self.output_width = output_width
        # New branches must not change common policy initialization or RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if kind == "pi05_siglip":
                self.backbone = copy.deepcopy(reference_siglip)
                self.projector = nn.Identity()
                self.patch_size = 14
            else:
                import timm

                self.backbone = timm.create_model(
                    DINO_MODELS[kind],
                    pretrained=False,
                    num_classes=0,
                    global_pool="token",
                    dynamic_img_size=True,
                )
                self.projector = nn.Linear(self.backbone.num_features, output_width)
                nn.init.normal_(self.projector.weight, std=0.02)
                nn.init.zeros_(self.projector.bias)
                self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.register_buffer(
            "pixel_mean",
            torch.tensor([0.485, 0.456, 0.406])[None, :, None, None],
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor([0.229, 0.224, 0.225])[None, :, None, None],
            persistent=False,
        )

    def initial_state_dict(self) -> dict[str, torch.Tensor]:
        """Read a local encoder and retain the initialized DINO projector."""
        from safetensors.torch import load_file

        path = Path(self.weights_path).expanduser()
        if path.is_dir():
            path = path / "model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"Missing initial goal encoder weights: {path}")
        incoming = load_file(str(path), device="cpu")
        expected = self.backbone.state_dict()
        if incoming.keys() != expected.keys():
            raise RuntimeError(
                f"Goal encoder {self.kind} weights do not match its architecture: "
                f"missing={sorted(expected.keys() - incoming.keys())[:8]}, "
                f"unexpected={sorted(incoming.keys() - expected.keys())[:8]}"
            )
        for key, value in incoming.items():
            if value.shape != expected[key].shape:
                raise RuntimeError(
                    f"Goal encoder shape mismatch for {key}: "
                    f"{tuple(value.shape)} != {tuple(expected[key].shape)}"
                )
        state = self.state_dict()
        state.update({f"backbone.{key}": value for key, value in incoming.items()})
        return state

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Return projected spatial tokens, retaining the encoder gradient graph."""
        if image.ndim != 4:
            raise ValueError("Goal image must be a batch of RGB images")
        if image.shape[1] == 3:
            pixels = image
        elif image.shape[-1] == 3:
            pixels = image.permute(0, 3, 1, 2)
        else:
            raise ValueError("Goal image must have three RGB channels")
        if pixels.shape[-2:] != (224, 224):
            raise ValueError("Independent goal encoders require full 224x224 inputs")
        if self.kind == "pi05_siglip":
            tokens, _ = self.backbone(image)
            return tokens
        pixels = (
            (pixels.float() + 1.0) * 0.5 - self.pixel_mean.float()
        ) / self.pixel_std.float()
        pixels = pixels.to(self.backbone.patch_embed.proj.weight.dtype)
        features = self.backbone.forward_features(pixels)
        patches = features[:, self.backbone.num_prefix_tokens :]
        expected_patches = (224 // self.patch_size) ** 2
        if patches.shape[1] != expected_patches:
            raise RuntimeError(
                f"Unexpected {self.kind} patch count: {patches.shape[1]}"
            )
        return self.projector(patches.to(self.projector.weight.dtype))

    def set_precision(self, dtype: torch.dtype) -> None:
        """Use policy precision, preserving OpenPI SigLIP's fp32 stem/positions."""
        self.to(dtype=dtype)
        self.pixel_mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.pixel_mean.device
        )[None, :, None, None]
        self.pixel_std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.pixel_std.device
        )[None, :, None, None]
        if self.kind == "pi05_siglip" and dtype == torch.bfloat16:
            for name, param in self.backbone.named_parameters():
                if name in {"stem.weight", "stem.bias", "pos_embedding"}:
                    param.data = param.data.float()

    def set_gradient_checkpointing(
        self, enabled: bool, use_reentrant: bool = False
    ) -> None:
        """Apply the policy's checkpointing choice to this independent encoder."""
        if self.kind == "pi05_siglip":
            self.backbone.encoder.gradient_checkpointing = enabled
            self.backbone.encoder.gradient_checkpointing_use_reentrant = use_reentrant
        else:
            if enabled and use_reentrant:
                raise ValueError(
                    "Independent DINO encoders require non-reentrant checkpointing"
                )
            self.backbone.set_grad_checkpointing(enabled)
