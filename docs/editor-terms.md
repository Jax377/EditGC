# Image editors and published results

The code archive contains prompts, settings, software for calling the editors and
numerical results. The [thesis](../thesis/README.md) illustrates selected edits.
The release excludes the image collections, editor checkpoints, account identifiers
and credentials. The [environment record](../SETUP_LOG.md)
gives the model identifiers used in the experiments.

An input photograph, the editor software, its parameters and the generated image
can each have different terms. A provider's statement about output ownership
does not clear the input image. The benchmark keeps the [source label](../DATA_LICENSES.md)
on every edit. A third party preparing a reproduction must also have permission
to provide the selected inputs to any external service it uses.

## Hosted editors

### Google Vertex AI

The experiment used Gemini image models through the Google Cloud API.
Under the [Google Cloud Service Specific Terms](https://cloud.google.com/terms/service-terms/),
the generative AI provisions treat generated output as customer data and Google
claims no ownership in new intellectual property in the output. The terms also
restrict using the service or its output for competing models or model substitution.

Section 7 of the general service terms for Google Cloud covers benchmarking.
It conditions public reporting on the customer conducting its own test, providing
the information necessary to replicate it and allowing Google to benchmark its
public products or services and publish the results. Separate written consent
applies to work on behalf of a hyperscale cloud provider. The
[May 2026 version](https://cloud.google.com/legal/archive/terms/service-terms/index-20260529)
also sets out these conditions. Actual terms depend on the customer's agreement.
The [replication record](vertex-benchmark.md) describes the test and distinguishes
the preview and production model identifiers.

For a preview model, use the terms in effect for the specific service and date.
Google names Gemini 3 Pro Image in an exception to its additional preview use
restrictions in the [preview terms](https://cloud.google.com/terms/genai-preview-products)
and the [April 2026 archive](https://cloud.google.com/archive/terms/genai-preview-products-20260422).
That exception has a defined product scope and cannot be generalized to every
Gemini deployment or used to clear source photographs.

### OpenAI Images API

The [OpenAI Services Agreement](https://openai.com/policies/services-agreement/)
addresses output rights in Section 4. Between the contracting parties, the customer
owns the output to the extent allowed by law. The customer is responsible for input
permissions, output review and subsequent use. Section 3 includes restrictions on
developing competing models. OpenAI's [publication policy](https://openai.com/policies/sharing-publication-policy/)
welcomes API research. Any account-specific access, confidentiality and preview
conditions still apply to the particular model version.

## Local editors

| Editor | Software or checkpoint terms | Implications for this comparison |
| --- | --- | --- |
| FLUX.2 klein 4B | The [4B release](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and [inference code](https://github.com/black-forest-labs/flux2) identify Apache 2.0. | The license is specific to the selected variant. Input and output rights still need separate consideration. |
| FLUX.2 dev | The [NF4 version](https://huggingface.co/diffusers/FLUX.2-dev-bnb-4bit) is subject to the [FLUX non-commercial terms](https://huggingface.co/black-forest-labs/FLUX.2-dev/blob/main/LICENSE.md). | The model is for non-commercial, non-production use under these terms. Sections 2(d) and 2(e) address outputs. BFL does not claim output ownership. The terms prohibit training a competitive FLUX model with outputs and require filtering or review for unlawful or infringing content before sharing, including privately. Observe applicable AI disclosure requirements. |
| Qwen-Image-Edit-2509 | The [base](https://huggingface.co/Qwen/Qwen-Image-Edit-2509), [QuantStack GGUF conversion](https://huggingface.co/QuantStack/Qwen-Image-Edit-2509-GGUF) and [code](https://github.com/QwenLM/Qwen-Image) identify Apache 2.0. | We used Q4_K_M weights. The license of the download does not determine the rights to each edited image. |
| InstructPix2Pix | The [checkpoint card](https://huggingface.co/timbrooks/instruct-pix2pix) identifies MIT. The [authors' notice](https://github.com/timothybrooks/instruct-pix2pix/blob/main/LICENSE) points to the underlying [CreativeML Open RAIL-M license](https://github.com/timothybrooks/instruct-pix2pix/blob/main/stable_diffusion/LICENSE). | Sections 5 and 6 and Attachment A address restricted uses and responsibility for outputs. The licensor claims no rights in generated output subject to those terms. |
| OmniGen2 | The [weights](https://huggingface.co/OmniGen2/OmniGen2) and [implementation](https://github.com/VectorSpaceLab/OmniGen2) identify Apache 2.0. | The editor runs in its own environment. The software license alone cannot authorize redistribution of the images. |

The local pipelines also use [Diffusers](https://github.com/huggingface/diffusers/blob/main/LICENSE).
Anyone distributing Apache-licensed components must observe the applicable
[license, change and notice requirements](https://www.apache.org/licenses/LICENSE-2.0#redistribution).
The numerical tables are separate from copies of those libraries or model files.
The EditGC training recipes use constructed examples and source data. The editor
outputs are used to evaluate the method.
