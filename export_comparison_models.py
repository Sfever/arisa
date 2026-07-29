"""Export the external comparison detectors to dynamic-batch ONNX.

This is a packaging utility, not a training script. It expects the original
downloaded checkpoints and exports only inference graphs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import timm
import torch
from safetensors.torch import load_file
from torch import nn


DEFAULT_SOURCE_ROOT = (
    Path.home() / ".cache" / "external-ai-detectors" / "downloads"
)
DEFAULT_OUTPUT_DIR = (
    Path.home() / ".cache" / "external-ai-detectors" / "onnx"
)


class CommunityForensicsExport(nn.Module):
    """Community Forensics ViT-S/16 binary logit model."""

    def __init__(self, checkpoint: Path) -> None:
        super().__init__()
        self.vit = timm.create_model(
            "vit_small_patch16_224.augreg_in21k_ft_in1k",
            pretrained=False,
        )
        self.vit.head = nn.Linear(384, 1)
        state = load_file(str(checkpoint), device="cpu")
        self.load_state_dict(state, strict=True)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.vit(image)


class BFreeExport(nn.Module):
    """B-Free ViT-B/14 operating on five pre-extracted 504px crops."""

    def __init__(self, checkpoint: Path) -> None:
        super().__init__()
        self.vit = timm.create_model(
            "vit_base_patch14_reg4_dinov2.lvd142m",
            num_classes=1,
            pretrained=False,
        )
        self.vit.set_input_size(img_size=504)
        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )["model"]
        self.vit.load_state_dict(state, strict=True)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        batch = crops.shape[0]
        logits = self.vit(crops.flatten(0, 1))
        return logits.reshape(batch, 5, -1).mean(dim=1)


class GAPLExport(nn.Module):
    """GAPL CLIP-L/14 + LoRA + prototype-attention binary logit model."""

    def __init__(self, checkpoint: Path) -> None:
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import CLIPVisionConfig, CLIPVisionModel

        config = CLIPVisionConfig(
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=24,
            num_attention_heads=16,
            image_size=224,
            patch_size=14,
            hidden_act="quick_gelu",
            layer_norm_eps=1e-5,
            attention_dropout=0.0,
        )
        base = CLIPVisionModel(config)
        peft_model = get_peft_model(
            base,
            LoraConfig(
                task_type="FEATURE_EXTRACTION",
                r=16,
                lora_alpha=32,
                lora_dropout=0.1,
                target_modules=["q_proj", "k_proj", "v_proj"],
            ),
        )
        self.feature_extractor = peft_model.base_model.model.vision_model
        self.foren_proj = nn.Linear(1024, 128, bias=False)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=128,
            num_heads=4,
            batch_first=True,
        )
        self.fc = nn.Linear(128, 1, bias=False)

        checkpoint_data = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        missing, unexpected = self.load_state_dict(
            checkpoint_data["model"], strict=False
        )
        if missing or unexpected:
            raise RuntimeError(
                f"GAPL checkpoint mismatch: missing={missing}, "
                f"unexpected={unexpected}"
            )
        self.register_buffer(
            "prototype", checkpoint_data["prototype"].clone()
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(image).pooler_output
        features = torch.nn.functional.normalize(
            self.foren_proj(features), dim=1
        )
        prototype = self.prototype.unsqueeze(0).expand(
            image.shape[0], -1, -1
        )
        attended, _ = self.cross_attention(
            query=features.unsqueeze(1),
            key=prototype,
            value=prototype,
            need_weights=False,
        )
        return self.fc(attended.squeeze(1))


MODEL_SPECS = {
    "community_forensics": {
        "filename": "community_forensics.onnx",
        "checkpoint": Path("commfor-model-224") / "model.safetensors",
        "constructor": CommunityForensicsExport,
        "input_shape": (1, 3, 224, 224),
        "input_name": "image",
        "preprocessing": "resize_shorter_256_center_crop_224_imagenet",
    },
    "bfree": {
        "filename": "bfree.onnx",
        "checkpoint": (
            Path("BFREE_dino2reg4")
            / "BFREE_dino2reg4"
            / "model_epoch_best.pth"
        ),
        "constructor": BFreeExport,
        "input_shape": (1, 5, 3, 504, 504),
        "input_name": "crops",
        "preprocessing": "five_aligned_504_crops_imagenet",
    },
    "gapl": {
        "filename": "gapl.onnx",
        "checkpoint": Path("GAPL") / "checkpoint.pt",
        "constructor": GAPLExport,
        "input_shape": (1, 3, 224, 224),
        "input_name": "image",
        "preprocessing": "center_crop_224_imagenet",
    },
}


def export_model(
    name: str,
    source_root: Path,
    output_dir: Path,
) -> dict[str, object]:
    spec = MODEL_SPECS[name]
    checkpoint = source_root / spec["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    model = spec["constructor"](checkpoint).eval()
    example = torch.randn(spec["input_shape"], dtype=torch.float32)
    with torch.inference_mode():
        torch_output = model(example).cpu().numpy()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / spec["filename"]
    torch.onnx.export(
        model,
        (example,),
        output_path,
        input_names=[spec["input_name"]],
        output_names=["logit"],
        opset_version=17,
        dynamo=False,
        external_data=True,
        dynamic_axes={
            spec["input_name"]: {0: "batch"},
            "logit": {0: "batch"},
        },
    )

    session = ort.InferenceSession(
        str(output_path), providers=["CPUExecutionProvider"]
    )
    onnx_output = session.run(
        ["logit"], {spec["input_name"]: example.numpy()}
    )[0]
    max_abs_error = float(np.max(np.abs(torch_output - onnx_output)))
    mean_abs_error = float(np.mean(np.abs(torch_output - onnx_output)))
    metadata = {
        "model": name,
        "source_checkpoint": str(checkpoint),
        "onnx": str(output_path),
        "input_name": spec["input_name"],
        "input_shape": ["batch", *spec["input_shape"][1:]],
        "output_name": "logit",
        "output_semantics": "sigmoid(logit) = AI probability",
        "threshold": 0.5,
        "preprocessing": spec["preprocessing"],
        "opset": 17,
        "dynamic_batch": True,
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
    }
    metadata_path = output_path.with_suffix(".parity.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "models",
        nargs="*",
        choices=MODEL_SPECS,
        default=list(MODEL_SPECS),
    )
    parser.add_argument(
        "--source-root", type=Path, default=DEFAULT_SOURCE_ROOT
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    for model_name in args.models:
        export_model(
            model_name,
            args.source_root.expanduser().resolve(),
            args.output_dir.expanduser().resolve(),
        )
