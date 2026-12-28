# Software used for the thesis

These are the environments recorded for the experiments. The
[installation guide](docs/setup.md) describes the smaller environment used by the tests.

| Task | Python | Components |
| --- | --- | --- |
| Main process on Windows | 3.11.15 | PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, transformers 5.8.0. See [uv.lock](uv.lock). |
| EditGC matching | 3.11 | romav2 2.0.1 installed without dependency resolution, torch 2.13.0+cu126, torchvision 0.28.0+cu126. See [worker setup](docs/weights.md). |
| Matcher training on Linux | 3.11.16 | PyTorch 2.11.0+cu130, romav2 2.0.1, patched romatch 0.1.2. See [training dependencies](scripts/cluster/requirements-cluster.lock.txt). |
| OmniGen2 worker | Separate environment | PyTorch 2.6.0+cu124, transformers 4.51.3 |

## Comparison metrics

| Method | Version or revision | Setting |
| --- | --- | --- |
| Depth Anything V2 | transformers 5.8.0 | Large, Hugging Face conversion |
| Metric3D v2 | Downloaded 25 May 2026 | ViT Large, aspect ratio preserved with padding |
| PiDiNet | `d21aa881` | `table5_pidinet.pth` |
| Perspective Fields | `d54be737` | PersNet-360Cities |
| GeoCalib | `747054d7` | Pinhole camera |
| NeurVPS | `72d95024` | ScanNet for rooms, SU3 for streets |
| MEt3R | met3r 1.0.1 | MASt3R reconstruction |
| Structure distance | dinov2-small | Full-image patch features |
| RoMa | romatch 0.1.2 | Indoor weights, first pass |
| SSIM and LPIPS | pyiqa 0.1.15.post2 | SSIM on luminance, LPIPS with the default network of this implementation |
| DreamSim | dreamsim 0.2.1 | Ensemble |
| CLIP | open-clip-torch 3.3.0 | ViT-B-32 with OpenAI weights |

See [metric settings](thesis/tables/appendix_metric_settings.tex) and
[implementation checks](docs/metric_fidelity.md). Several libraries require separate
downloads. The main lock does not install all comparison metrics.

## Editors

The [run configurations](configs/generation/runs) give each provider's parameters.
The identifiers below distinguish the versions used for the comparison.

| Editor | Identifier |
| --- | --- |
| FLUX.2 klein 4B | `black-forest-labs/FLUX.2-klein-4B` |
| FLUX.2 dev | `diffusers/FLUX.2-dev-bnb-4bit`, NF4 with bitsandbytes 0.49.2 |
| Qwen-Image-Edit | `Qwen/Qwen-Image-Edit-2509` with `Qwen-Image-Edit-2509-Q4_K_M.gguf` from `QuantStack/Qwen-Image-Edit-2509-GGUF` |
| InstructPix2Pix | `timbrooks/instruct-pix2pix` |
| OmniGen2 | `OmniGen2/OmniGen2` |
| OpenAI | `gpt-image-2` and `gpt-image-2.5-flare` |
| Google | `gemini-3-pro-image-preview`, `gemini-3-pro-image` and `gemini-nano-banana-2.1` |

The newer OpenAI and Google models occur in the separate HoliCity II experiment.
Hosted models can change or become unavailable. A new request may give a different image.
