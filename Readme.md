# StableDiffusion Model to LCM OpenVINO converter

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run `install.bat`.

It creates a Python 3.11 environment in `env` (uv downloads Python 3.11 if needed) and installs the exact package versions from `requirements.lock.txt`.
Running it again recreates `env` from scratch.

The versions in `requirements.txt` are the same as in [FastSD CPU](https://github.com/rupeshs/fastsdcpu/blob/main/requirements.txt), so that it can load the converted models. `requirements.lock.txt` is generated from `requirements.txt`. After changing `requirements.txt`, regenerate it with the command shown at the top of the lock file.

## Convert a model

Run `start-gui.bat`, choose a model and click Convert.

The model can be a safetensors file, a local diffusers folder or a Hugging Face model id. The OpenVINO model is saved in the folder you choose.

An SD 1.5 model needs about 10 GB of free disk space while converting, the result is about 4 to 5 GB. SDXL models need more.

FastSD CPU needs "xl" in the folder name of SDXL and SSD-1B models, so keep it in the name.

## Convert from the command line

Activate the environment first:

`env\Scripts\activate`

`python lcm-convert.py --model "path/to/model.safetensors" --name my-lcm-model --openvino my-lcm-model-openvino`

This bakes LCM-LoRA into the model, replaces the scheduler with LCM and saves the OpenVINO model to the `my-lcm-model-openvino` folder. No upload and no `optimum-cli` needed.

- `--model` can be a safetensors file, a local diffusers folder, or a Hugging Face model id (add `--huggingface`).
- Add `--sdxl` for SDXL models or `--ssd-1b` for SSD-1B models.
- The intermediate LCM model is kept in `models--local--my-lcm-model`. You can delete it after the conversion.
- The LCM-LoRA is downloaded from Hugging Face on first use. Safetensors files also need a few small config and tokenizer files from Hugging Face.

## Upload the LCM model to Hugging Face (optional)

`python lcm-convert.py --no-half --model Lykon/dreamshaper-7 --huggingface --name rupeshs/LCM-dreamshaper-7 --upload`

Thanks [Disty0](https://github.com/Disty0) for the conversion script.
This models can be used with [FastSD CPU](https://github.com/rupeshs/fastsdcpu)
