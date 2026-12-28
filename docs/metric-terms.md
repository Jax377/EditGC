# Comparison metrics and third-party terms

The [software record](../SETUP_LOG.md) identifies the implementations used in the thesis.
This release contains the benchmark adapters and numerical comparisons. It excludes
third-party checkpoint files, predicted depth maps, feature tensors and reconstructed
point clouds. The project's MIT license covers its own code. For each comparison,
obtain the model from its provider and check the terms for that specific file.
The [EditGC checkpoints](weights.md) have a separate record.

## Geometry

| Method | Software | Model used for the comparison |
| --- | --- | --- |
| Depth Anything V2 | [Apache 2.0](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/LICENSE) | The [Large checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf) is CC BY-NC 4.0. The Small model has different terms. |
| Metric3D v2 | [BSD 2-Clause](https://github.com/YvanYin/Metric3D/blob/main/LICENSE) | The [model repository](https://huggingface.co/JUGGHM/Metric3D/tree/main) supplies `metric_depth_vit_large_800k.pth`. It lists no separate weight license. The [maintainer](https://github.com/YvanYin/Metric3D/issues/170) asks commercial users to get in touch. |
| PiDiNet | [Research-use notice](https://github.com/hellozhuo/pidinet/blob/d21aa881/LICENSE) | The [authors](https://github.com/hellozhuo/pidinet/tree/d21aa881/trained_models) supply `table5_pidinet.pth` in the same repository. They ask to be contacted before commercial use. |
| Perspective Fields | [Adobe Research License](https://github.com/jinlinyi/PerspectiveFields/blob/d54be737/LICENSE) | [PersNet-360Cities](https://github.com/jinlinyi/PerspectiveFields/blob/d54be737/perspective2d/perspectivefields.py#L94-L99) loads `cvpr2023.pth`. The terms permit noncommercial use and prohibit redistributing the research materials. |
| GeoCalib | [Apache 2.0](https://github.com/cvg/GeoCalib/blob/747054d7/LICENSE) | The authors release their [trained weights](https://github.com/cvg/GeoCalib/tree/747054d7#license) under CC BY 4.0. We use the pinhole model. |
| NeurVPS | [MIT](https://github.com/zhou13/neurvps/blob/72d95024/LICENSE) | The [ScanNet and SU3 models](https://huggingface.co/yichaozhou/neurvps/tree/main/Pretrained) are separate downloads. The model page lists no separate weight license. |
| MEt3R | [MIT](https://github.com/mohammadasim98/met3r/blob/master/LICENSE) for MEt3R, [MIT](https://github.com/mhamilton723/FeatUp/blob/main/LICENSE) for FeatUp | The [default pipeline](https://github.com/mohammadasim98/met3r/blob/master/met3r/met3r.py#L63-L78) uses MASt3R for reconstruction and DINO features with FeatUp. See the checkpoint restrictions below. |
| Structure distance | [DINOv2, Apache 2.0](https://github.com/facebookresearch/dinov2#license) | The [DINOv2 Small model card](https://huggingface.co/facebook/dinov2-small) also specifies Apache 2.0. |
| RoMa | [MIT except for DINOv2](https://github.com/Parskatt/RoMa/tree/77f8d68#license) | The [loader](https://github.com/Parskatt/RoMa/blob/77f8d68/romatch/models/model_zoo/__init__.py#L5-L13) retrieves the indoor matcher and DINOv2 separately. The code license does not specify separate terms for the indoor checkpoint. |

The [MASt3R model card](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric#license)
specifies CC BY-NC-SA 4.0 and requires users to accept the applicable training-data
and base-checkpoint licenses. NAVER's [checkpoint notice](https://github.com/naver/mast3r/blob/main/CHECKPOINTS_NOTICE)
includes the Niantic Map Free restrictions. These distinguish academic comparison
results from commercial use. The optional [DUSt3R backend](https://github.com/naver/dust3r#checkpoints)
has its own checkpoint conditions.

## Appearance

| Method | Software and weights |
| --- | --- |
| SSIM and LPIPS | [IQA-PyTorch 0.1.15.post2](https://pypi.org/project/pyiqa/0.1.15.post2/) specifies the [NTU S-Lab license](https://github.com/chaofengc/IQA-PyTorch/blob/v0.1.15/LICENSE-S-Lab) and [CC BY-NC-SA 4.0](https://github.com/chaofengc/IQA-PyTorch/blob/v0.1.15/LICENSE). Both files ship with that version despite its Apache package metadata. SSIM needs no weights. LPIPS uses [AlexNet and version 0.1 calibration](https://github.com/chaofengc/IQA-PyTorch/blob/v0.1.15/pyiqa/default_model_configs.py#L22-L31). The [original LPIPS implementation](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE) is BSD 2-Clause. |
| DreamSim | The [code](https://github.com/ssundaram21/dreamsim/blob/main/LICENSE) is MIT. The [ensemble](https://github.com/ssundaram21/dreamsim/blob/main/dreamsim/model.py#L201-L203) loads DINO, OpenCLIP and CLIP weights and learned adapters. The software license alone does not establish redistribution terms for all these files. |
| CLIP | [OpenCLIP 3.3.0](https://github.com/mlfoundations/open_clip/blob/v3.3.0/LICENSE) and [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/LICENSE) use MIT for code. The [ViT-B-32 configuration](https://github.com/mlfoundations/open_clip/blob/v3.3.0/src/open_clip/pretrained.py#L160-L165) lists both an OpenAI download and a [timm conversion](https://huggingface.co/timm/vit_base_patch32_clip_224.openai) labelled Apache 2.0. |

## Other registered comparisons

[Clean-FID](https://github.com/GaParmar/clean-fid/blob/main/LICENSE) has MIT code.
Its [downloader](https://github.com/GaParmar/clean-fid/blob/main/cleanfid/downloads_helper.py)
fetches a separate Inception model hosted by NVIDIA. The downloader supplies no
separate redistribution grant for that file.

The optional vision-language judge uses [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
under Apache 2.0 or a hosted Gemini model. The latter sends the images to Vertex AI
under the applicable [Google Cloud terms](https://cloud.google.com/terms/service-terms/).
