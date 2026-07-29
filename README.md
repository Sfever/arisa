# ARISA — Adaptive Representation for Image Source Attribution

ARISA is a representation-based binary image-attribution model that separates
AI-generated images from real photographs. It uses a fine-tuned ConvNeXt-Base
backbone and is designed for high AI recall at substantially lower inference
cost than multimodal language models.

The current policy reaches **75.40% balanced accuracy**, **89.62% AI recall**,
and **61.18% real specificity** on the frozen
[AIGenImages2026](https://huggingface.co/datasets/pthan12/AIGenImages2026)
generalization set. It also detects **76.76%** of the 10,217 AI-generated
photographs in the
[GPT-Image-2](https://huggingface.co/datasets/Scam-AI/gpt-image-2) set.

## Architecture

ARISA retains the standard ConvNeXt-Base representation pipeline. It does not
use an explicit artifact, DCT, or frequency branch.

| Property | Value |
|---|---:|
| Backbone | ConvNeXt-Base |
| Total parameters | 87,568,514 |
| Input | 224×224 RGB |
| Preprocessing | Stretch resize and ImageNet normalization |
| Output | Binary real/AI score |
| Production AI threshold | 0.475757569 |
| Stage-two trainable parameters | approximately 25.35M |

## Deployment

Use [`arisa.onnx`](arisa.onnx) for deployment. The model uses ONNX opset 17
and supports dynamic batch sizes.

| Tensor | Contract |
|---|---|
| Input name | `input_0` |
| Input shape | `[batch, 3, 224, 224]` |
| Input type | `float32` |
| Output name | `output_0` |
| Output shape | `[batch, 2]` logits |
| Class order | `[ai, real]` |

Preprocessing:

1. Convert the image to RGB.
2. Stretch-resize it to 224×224.
3. Scale pixel values to `[0, 1]`.
4. Normalize channels with ImageNet mean `(0.485, 0.456, 0.406)` and standard
   deviation `(0.229, 0.224, 0.225)`.
5. Transpose to NCHW layout and add the batch dimension.

Apply softmax to the two output logits. Classify the image as **AI** when the
probability at index `0` is at least **0.475757569**; otherwise classify it as
**real**.

The ONNX file can be used directly with any runtime supporting opset 17, such
as ONNX Runtime with CPU, CUDA, TensorRT, or another compatible execution
provider. No project-specific inference wrapper is required.

The original PyTorch training checkpoint is available as
[`arisa.pth.tar`](arisa.pth.tar). Export parity and metadata are recorded in
[`arisa.parity.json`](arisa.parity.json).

| File | Size | SHA-256 |
|---|---:|---|
| `arisa.onnx` | 350,439,001 bytes | `b477ccfa3c44a2ec1a54e8fb4b62981ed4202d14d50a20cd2f1ab0e65c8d637f` |
| `arisa.pth.tar` | 553,227,583 bytes | `e89dd9bad2da915758ffa567bc9702a29dffea7f6f456fe8a92034ff3ad1d5cc` |

### Demo UI

The included Gradio demo accepts one image upload and runs ARISA. It can also
perform live, same-image comparison with optional locally installed exports:

- ARISA
- [GAPL](https://huggingface.co/AbyssLumine/GAPL)
- [B-Free](https://github.com/grip-unina/B-Free)
- [Community Forensics](https://huggingface.co/OwensLab/commfor-model-224)

Only ARISA's own weights are distributed with this project. GAPL, B-Free, and
Community Forensics weights and derived ONNX files are **not redistributed**.
The output table reports each locally available detector's independent
decision, AI and real probabilities, threshold, execution provider, and
inference time. It does not compute an ensemble vote. Qwen is not included.

```bash
pip install -r requirements.txt
python app.py
```

Open the local URL printed by Gradio. The demo automatically uses ONNX Runtime
CUDA when available and falls back to CPU. For GPU deployment, install
`onnxruntime-gpu` in place of `onnxruntime`.

The demo is reusable with another compatible ARISA export, comparison-model
directory, or operating threshold:

```bash
python app.py --model path/to/model.onnx --comparison-dir path/to/models --threshold 0.475757569 --server-name 0.0.0.0 --port 7860
```

Run `python app.py --help` for all launch options. The reusable
`create_demo()`, `compare_image()`, and `classify()` functions can also be
imported from `app.py` without starting a server.

To compare external detectors, obtain their checkpoints directly from the
upstream projects under their respective licenses, export them into a local
cache, and point the demo to that cache:

```bash
python export_comparison_models.py gapl bfree community_forensics --source-root path/to/upstream-checkpoints --output-dir path/to/local-cache
python app.py --comparison-dir path/to/local-cache
```

The generated comparison exports use dynamic batch size and ONNX opset 17.


## Training

ARISA uses two-stage fine-tuning:

1. **Representation learning:** the complete ImageNet-pretrained
   ConvNeXt-Base is fine-tuned on 572,423 binary training images assembled from
   [CommunityForensics-Small](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small)
   and
   [Defactify](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset).
2. **Specificity refinement:** the final ConvNeXt stage and classifier are
   fine-tuned on a 66,740-row hard-real/refined set while the earlier
   representation stages remain frozen.

The second stage improves the operating balance from **69.86%** to **75.40%**
balanced accuracy. AI recall changes from **94.45%** to **89.62%**, while real
specificity rises from **45.26%** to **61.18%**.

## Evaluation protocol

- **[AIGenImages2026](https://huggingface.co/datasets/pthan12/AIGenImages2026):**
  1,118 images comprising 559 matched real/AI pairs from unseen generators.
  All reported “accuracy” plots use balanced accuracy on this set.
- **[GPT-Image-2 photographs](https://huggingface.co/datasets/Scam-AI/gpt-image-2):**
  10,217 AI-positive photographs. Because this set contains no real negatives,
  only AI recall is identifiable.
- All AI source labels count as AI in the binary task.
- External models use their published preprocessing and default threshold.
- The ARISA threshold was calibrated without external labels. The development
  epoch was selected after inspecting external diagnostics, so these numbers
  should be treated as development evidence rather than a pristine final-test
  estimate.

## Benchmark results

| Model | AIGen balanced accuracy | AI recall | Real specificity | GPT-Image-2 recall | AIGen img/s |
|---|---:|---:|---:|---:|---:|
| **[GAPL](https://huggingface.co/AbyssLumine/GAPL)** | **85.87%** | 81.04% | 90.70% | 67.40% | 11.14 |
| [Qwen3.5-2B thinking](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) | 81.40% | 67.26% | 95.53% | 75.88% | 0.79 |
| [Qwen3.5-2B non-thinking](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) | 81.13% | 68.87% | 93.38% | 45.75% | 0.77 |
| **ARISA current policy** | 75.40% | **89.62%** | 61.18% | **76.76%** | **28.14** |
| [B-Free](https://github.com/grip-unina/B-Free) | 75.04% | 52.06% | **98.03%** | 21.96% | 1.67 |
| [Community Forensics](https://huggingface.co/OwensLab/commfor-model-224) | 72.36% | 47.05% | 97.67% | 10.25% | 23.40 |
| Actual random run, seed 42 | 47.58% | 50.09% | 45.08% | 50.13% | — |


## Accuracy versus parameter count

![AIGen balanced accuracy versus model parameter count](assets/accuracy-vs-parameters.png)

ARISA is approximately 23 times smaller than the nominal 2B Qwen model and
uses fewer than one-third of GAPL's parameters. 

Qwen parameter points use the nominal language-model class and exclude the
separate vision projector. All CNN, ViT, GAPL, and B-Free counts were computed
from instantiated model parameters.

Please note that the result of other detector might be a result of contaminated train set. And Qwen's result is obtained by running a quantized model.

## Accuracy versus speed

![AIGen balanced accuracy versus measured throughput](assets/accuracy-vs-speed.png)

ARISA and older CNN runs use PyTorch or ONNX Runtime on CUDA,
external detectors use FP32 PyTorch/CUDA, and Qwen uses 
llama.cpp/Vulkan with Q4 Quantization.

Unless stated otherwise, all tests are completed on RTX 5060 mobile with all layers in VRAM.
