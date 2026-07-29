"""Reusable Gradio demo for live ONNX detector comparison."""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = Path(
    os.environ.get("ARISA_MODEL_PATH", APP_DIR / "arisa.onnx")
).expanduser()
DEFAULT_COMPARISON_DIR = Path(
    os.environ.get(
        "ARISA_COMPARISON_DIR",
        Path.home()
        / ".cache"
        / "external-ai-detectors"
        / "onnx",
    )
).expanduser()
DEFAULT_AI_THRESHOLD = float(
    os.environ.get("ARISA_AI_THRESHOLD", "0.475757569")
)
IMAGENET_MEAN = np.asarray(
    (0.485, 0.456, 0.406), dtype=np.float32
)
IMAGENET_STD = np.asarray(
    (0.229, 0.224, 0.225), dtype=np.float32
)


@dataclass(frozen=True)
class ModelSpec:
    path: Path
    threshold: float
    preprocessing: str
    output_kind: str


def create_model_specs(
    arisa_path: str | Path = DEFAULT_MODEL_PATH,
    comparison_dir: str | Path = DEFAULT_COMPARISON_DIR,
    arisa_threshold: float = DEFAULT_AI_THRESHOLD,
) -> dict[str, ModelSpec]:
    comparison_dir = Path(comparison_dir).expanduser().resolve()
    model_specs = {
        "ARISA": ModelSpec(
            path=Path(arisa_path).expanduser().resolve(),
            threshold=arisa_threshold,
            preprocessing="arisa",
            output_kind="two_class_ai_first",
        ),
    }
    optional_specs = {
        "GAPL": ModelSpec(
            path=comparison_dir / "gapl.onnx",
            threshold=0.5,
            preprocessing="gapl",
            output_kind="binary_logit",
        ),
        "B-Free": ModelSpec(
            path=comparison_dir / "bfree.onnx",
            threshold=0.5,
            preprocessing="bfree",
            output_kind="binary_logit",
        ),
        "Community Forensics": ModelSpec(
            path=comparison_dir / "community_forensics.onnx",
            threshold=0.5,
            preprocessing="community_forensics",
            output_kind="binary_logit",
        ),
    }
    model_specs.update(
        {
            name: spec
            for name, spec in optional_specs.items()
            if spec.path.is_file()
        }
    )
    return model_specs


@lru_cache(maxsize=4)
def get_session(model_path: str) -> ort.InferenceSession:
    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {path}")

    available = set(ort.get_available_providers())
    provider_preference = os.environ.get(
        "ARISA_EXECUTION_PROVIDER", "auto"
    ).lower()
    if provider_preference == "cpu":
        providers = ["CPUExecutionProvider"]
    elif provider_preference == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                "CUDAExecutionProvider was requested but is unavailable"
            )
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = [
            provider
            for provider in (
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            )
            if provider in available
        ]
    if not providers:
        raise RuntimeError("No compatible ONNX Runtime provider")

    options = ort.SessionOptions()
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    return ort.InferenceSession(
        str(path), sess_options=options, providers=providers
    )


def normalize_image(image: Image.Image) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(array, (2, 0, 1)).astype(
        np.float32, copy=False
    )


def center_crop(image: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    if width < size or height < size:
        missing_width = max(size - width, 0)
        missing_height = max(size - height, 0)
        image = ImageOps.expand(
            image,
            border=(
                missing_width // 2,
                missing_height // 2,
                (missing_width + 1) // 2,
                (missing_height + 1) // 2,
            ),
            fill=0,
        )
        width, height = image.size
    left = int(round((width - size) / 2.0))
    top = int(round((height - size) / 2.0))
    return image.crop((left, top, left + size, top + size))


def resize_shorter_side(
    image: Image.Image, size: int
) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    if width <= height:
        output_size = (size, int(size * height / width))
    else:
        output_size = (int(size * width / height), size)
    return image.resize(output_size, Image.Resampling.BILINEAR)


def preprocess_arisa(image: Image.Image) -> np.ndarray:
    resized = image.convert("RGB").resize(
        (224, 224), Image.Resampling.BILINEAR
    )
    return normalize_image(resized)[None, ...]


def preprocess_gapl(image: Image.Image) -> np.ndarray:
    return normalize_image(center_crop(image, 224))[None, ...]


def preprocess_community_forensics(
    image: Image.Image,
) -> np.ndarray:
    resized = resize_shorter_side(image, 256)
    return normalize_image(center_crop(resized, 224))[None, ...]


def preprocess_bfree(image: Image.Image) -> np.ndarray:
    """Reproduce B-Free's aligned five-crop embedding wrapper."""
    patch_size = 14
    crop_size = 504
    crop_grid = crop_size // patch_size
    array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height, width = array.shape[:2]
    if height < patch_size or width < patch_size:
        repeat_height = max(
            int(np.ceil(patch_size / max(height, 1))), 1
        )
        repeat_width = max(
            int(np.ceil(patch_size / max(width, 1))), 1
        )
        array = np.tile(
            array, (repeat_height, repeat_width, 1)
        )
        height, width = array.shape[:2]

    grid_height = height // patch_size
    grid_width = width // patch_size
    array = array[
        : grid_height * patch_size,
        : grid_width * patch_size,
    ]

    if grid_height < crop_grid or grid_width < crop_grid:
        repeat_height = max(
            int(np.ceil(crop_grid / grid_height)), 1
        )
        repeat_width = max(
            int(np.ceil(crop_grid / grid_width)), 1
        )
        array = np.tile(
            array, (repeat_height, repeat_width, 1)
        )[:crop_size, :crop_size]
        grid_height = crop_grid
        grid_width = crop_grid

    height, width = array.shape[:2]
    center_top = (
        max((grid_height - crop_grid) // 2, 0) * patch_size
    )
    center_left = (
        max((grid_width - crop_grid) // 2, 0) * patch_size
    )
    positions = (
        (center_top, center_left),
        (0, 0),
        (height - crop_size, 0),
        (height - crop_size, width - crop_size),
        (0, width - crop_size),
    )
    crops = np.stack(
        [
            array[
                top : top + crop_size,
                left : left + crop_size,
            ]
            for top, left in positions
        ]
    ).astype(np.float32)
    crops = crops / 255.0
    crops = (crops - IMAGENET_MEAN) / IMAGENET_STD
    crops = np.transpose(crops, (0, 3, 1, 2))
    return crops[None, ...].astype(np.float32, copy=False)


PREPROCESSORS = {
    "arisa": preprocess_arisa,
    "gapl": preprocess_gapl,
    "bfree": preprocess_bfree,
    "community_forensics": preprocess_community_forensics,
}


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum()


def sigmoid(logit: float) -> float:
    if logit >= 0:
        return float(1.0 / (1.0 + np.exp(-logit)))
    exponential = np.exp(logit)
    return float(exponential / (1.0 + exponential))


def run_detector(
    image: Image.Image,
    model_name: str,
    model_specs: dict[str, ModelSpec],
) -> dict[str, object]:
    spec = model_specs[model_name]
    session = get_session(str(spec.path))
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    start = time.perf_counter()
    model_input = PREPROCESSORS[spec.preprocessing](image)
    output = session.run(
        [output_name], {input_name: model_input}
    )[0]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    if spec.output_kind == "two_class_ai_first":
        ai_probability = float(softmax(output[0])[0])
    else:
        ai_probability = sigmoid(float(np.asarray(output).reshape(-1)[0]))
    decision = (
        "AI-generated"
        if ai_probability >= spec.threshold
        else "Real photograph"
    )
    return {
        "model": model_name,
        "decision": decision,
        "ai_probability": ai_probability,
        "real_probability": 1.0 - ai_probability,
        "threshold": spec.threshold,
        "provider": session.get_providers()[0],
        "elapsed_ms": elapsed_ms,
    }


def compare_image(
    image: Image.Image | None,
    selected_models: list[str] | None,
    model_specs: dict[str, ModelSpec],
) -> tuple[list[list[object]], str]:
    if image is None:
        raise gr.Error("Upload an image first.")
    if not selected_models:
        raise gr.Error("Select at least one model.")

    results = []
    failures = []
    for model_name in selected_models:
        try:
            results.append(
                run_detector(image, model_name, model_specs)
            )
        except Exception as error:
            failures.append(f"**{model_name}:** {error}")

    rows = [
        [
            result["model"],
            result["decision"],
            f"{result['ai_probability']:.2%}",
            f"{result['real_probability']:.2%}",
            f"{result['threshold']:.2%}",
            result["provider"],
            f"{result['elapsed_ms']:.1f}",
        ]
        for result in results
    ]
    if not results:
        raise gr.Error("All selected models failed to run.")

    fastest = min(results, key=lambda result: result["elapsed_ms"])
    summary = (
        "Each detector is reported independently; no ensemble vote is "
        "computed.  \n"
        f"Fastest inference in this run: **{fastest['model']}** "
        f"({fastest['elapsed_ms']:.1f} ms)"
    )
    if failures:
        summary += "\n\n### Errors\n\n" + "\n\n".join(failures)
    return rows, summary


def classify(
    image: Image.Image | None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    ai_threshold: float = DEFAULT_AI_THRESHOLD,
) -> tuple[str, dict[str, float], str]:
    """Backward-compatible ARISA-only inference function."""
    if image is None:
        raise gr.Error("Upload an image first.")
    specs = create_model_specs(
        arisa_path=model_path,
        arisa_threshold=ai_threshold,
    )
    result = run_detector(image, "ARISA", specs)
    return (
        str(result["decision"]),
        {
            "AI-generated": float(result["ai_probability"]),
            "Real photograph": float(result["real_probability"]),
        },
        (
            f"**AI score:** {result['ai_probability']:.2%}  \n"
            f"**Decision threshold:** {ai_threshold:.2%}  \n"
            f"**Runtime:** `{result['provider']}`"
        ),
    )


def create_demo(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    ai_threshold: float = DEFAULT_AI_THRESHOLD,
    comparison_dir: str | Path = DEFAULT_COMPARISON_DIR,
) -> gr.Blocks:
    """Create a reusable same-image model-comparison application."""
    if not 0.0 <= ai_threshold <= 1.0:
        raise ValueError("AI threshold must be between 0 and 1")
    model_specs = create_model_specs(
        arisa_path=model_path,
        comparison_dir=comparison_dir,
        arisa_threshold=ai_threshold,
    )
    inference = partial(compare_image, model_specs=model_specs)
    model_names = list(model_specs)

    with gr.Blocks(title="ARISA Detector Comparison") as application:
        gr.Markdown(
            """
            # ARISA detector comparison

            Upload one image and run the selected detectors against the exact
            same pixels. Scores are model outputs, not proof of provenance.
            """
        )
        with gr.Row():
            image_input = gr.Image(
                type="pil",
                image_mode="RGB",
                sources=["upload"],
                label="Image",
                height=420,
            )
            with gr.Column():
                selected_models = gr.CheckboxGroup(
                    choices=model_names,
                    value=model_names,
                    label="ONNX models",
                    info=(
                        "Only locally installed detectors are listed. Each "
                        "keeps its published preprocessing and threshold."
                    ),
                )
                compare_button = gr.Button(
                    "Run comparison", variant="primary"
                )
                clear_button = gr.ClearButton(
                    [image_input], value="Clear image"
                )

        result_table = gr.Dataframe(
            headers=[
                "Model",
                "Decision",
                "AI probability",
                "Real probability",
                "Threshold",
                "Provider",
                "Time (ms)",
            ],
            datatype=["str"] * 7,
            interactive=False,
            wrap=True,
            label="Live same-image results",
        )
        summary_output = gr.Markdown()

        compare_button.click(
            fn=inference,
            inputs=[image_input, selected_models],
            outputs=[result_table, summary_output],
            api_name="compare",
            show_progress="full",
        )
        clear_button.click(
            fn=lambda: ([], ""),
            outputs=[result_table, summary_output],
            queue=False,
        )

    return application


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the ARISA ONNX comparison demo."
    )
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL_PATH
    )
    parser.add_argument(
        "--comparison-dir",
        type=Path,
        default=DEFAULT_COMPARISON_DIR,
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_AI_THRESHOLD
    )
    parser.add_argument(
        "--server-name",
        default=os.environ.get("ARISA_SERVER_NAME", "127.0.0.1"),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("ARISA_SERVER_PORT", "7860")),
    )
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


demo = create_demo()


if __name__ == "__main__":
    args = parse_args()
    create_demo(
        args.model, args.threshold, args.comparison_dir
    ).queue(
        default_concurrency_limit=1, max_size=16
    ).launch(
        server_name=args.server_name,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )
