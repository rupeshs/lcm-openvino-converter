# LCM OpenVINO converter

A simple tool that converts Stable Diffusion models (SD 1.5, SDXL and SSD-1B) to LCM OpenVINO models. LCM (Latent Consistency Model) generates images in only a few steps, and OpenVINO runs the model fast on Intel hardware.

The converted models can be used with:

- [FastSD CPU](https://github.com/rupeshs/fastsdcpu)
- [Intel OpenVINO AI plugins for GIMP](https://github.com/intel/openvino-ai-plugins-gimp)

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run `install.bat`.

It creates a Python 3.11 environment in `env` (uv downloads Python 3.11 if needed) and installs the exact package versions from `requirements.lock.txt`.
Running it again recreates `env` from scratch.

## Convert a model

Run `start-gui.bat`, choose a model and click Convert.

![LCM OpenVINO Converter window](images/gui.png)

The model can be a safetensors file, a local diffusers folder or a Hugging Face model id. The OpenVINO model is saved in the folder you choose.

An SD 1.5 model needs about 10 GB of free disk space while converting, the result is about 4 to 5 GB. SDXL models need more.

FastSD CPU needs "xl" in the folder name of SDXL and SSD-1B models, so keep it in the name.

### Few-step LoRA: LCM or DMD2

The converter merges a few-step LoRA into the model, so that it makes images in only a few steps.

| LoRA | Models | Use it for |
|---|---|---|
| LCM (default) | SD 1.5, SDXL, SSD-1B | All models, open license (OpenRAIL++) |
| [DMD2](https://huggingface.co/tianweiy/DMD2) | SDXL only | Better image quality in 4 steps |

A DMD2 model uses the LCM scheduler, so it runs like an LCM model. Use it with:

- 4 steps
- guidance scale 1.0. Higher values make burned images, and the negative prompt is not used
- 1024x1024 images

The DMD2 LoRA has a non-commercial license ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)). The models that you make with it have the same license.

### Add a style or character LoRA (optional)

Turn on "Add a style or character LoRA" to merge one LoRA into the model. It can be a safetensors file, for example from Civitai, or a Hugging Face id such as `nerijs/pixel-art-xl`.

- The LoRA must be made for the model type, SD 1.5 or SDXL. An error is shown if it does not fit. SSD-1B models and LyCORIS files (LoHa, LoKr, OFT) are not supported.
- The LoRA becomes a part of the model. Convert again to change its strength or to remove it.
- If the LoRA has a trigger word, use it in the prompt.

### Weight format

| Format | Use it for |
|---|---|
| FP32 (default) | Original quality, largest files |
| FP16 | Half the size of FP32, almost the same quality |
| INT8 | About a quarter of the size of FP32, small quality loss |
| INT4 | Smallest files, can lower the image quality |

INT8 and INT4 compress the UNet and the text encoders, the VAE is saved as FP16. INT4 is used only for the linear layers of the UNet, the rest is INT8.

### Intel NPU (SD 1.5 only)

Turn on "Intel NPU" to make a model for the NPU of Intel Core Ultra processors. The NPU can not run dynamic shapes, so the model has fixed sizes:

- 512x512 images, one image at a time
- FP16 weights
- no CFG, so the negative prompt is not used

The model is made for the NPU pipeline of FastSD CPU, which has its own folder layout (`unet.xml`, `text_encoder.xml`, `vae_decoder.xml` and `vae_encoder.xml` in one folder). To use it:

1. Keep "square" in the folder name. FastSD CPU uses its NPU pipeline only for these models.
2. Upload the folder to Hugging Face, for example `hf upload your-name/my-model-lcm-square-openvino my-model-lcm-square-openvino`. The NPU pipeline of FastSD CPU can not load a local folder yet.
3. Use the model id in FastSD CPU, and start it with `set DEVICE=NPU`.

The first start is slow, because OpenVINO compiles the model for the NPU. Use the latest NPU driver.

## Convert from the command line

Activate the environment first:

`env\Scripts\activate`

`python lcm-convert.py --model "path/to/model.safetensors" --name my-lcm-model --openvino my-lcm-model-openvino`

This bakes LCM-LoRA into the model, replaces the scheduler with LCM and saves the OpenVINO model to the `my-lcm-model-openvino` folder. No upload and no `optimum-cli` needed.

- `--model` can be a safetensors file, a local diffusers folder, or a Hugging Face model id (add `--huggingface`).
- Add `--sdxl` for SDXL models or `--ssd-1b` for SSD-1B models.
- Add `--distill dmd2` (with `--sdxl`) to merge the DMD2 LoRA instead of LCM-LoRA.
- Add `--lora "path/to/lora.safetensors"` to merge a style or character LoRA, and `--lora-strength` to change its strength (default 0.8).
- Add `--weight-format` with `fp32` (default), `fp16`, `int8` or `int4` to choose the weight format of the OpenVINO model.
- Add `--npu` to make an SD 1.5 model for the Intel NPU. The weight format is always `fp16`.
- The intermediate LCM model is kept in `models--local--my-lcm-model`. You can delete it after the conversion.
- The LCM or DMD2 LoRA is downloaded from Hugging Face on first use. Safetensors files also need a few small config and tokenizer files from Hugging Face.

## Upload the LCM model to Hugging Face (optional)

`python lcm-convert.py --no-half --model Lykon/dreamshaper-7 --huggingface --name rupeshs/LCM-dreamshaper-7 --upload`

Thanks [Disty0](https://github.com/Disty0) for the conversion script.
