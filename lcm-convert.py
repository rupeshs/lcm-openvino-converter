# From https://github.com/vladmandic/automatic/blob/master/cli/lcm-convert.py

import os
import argparse
from glob import glob
import torch
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
    AutoPipelineForText2Image,
    LCMScheduler,
)

parser = argparse.ArgumentParser("lcm_convert")
parser.add_argument("--name", help="Name of the new LCM model", type=str)
parser.add_argument(
    "--model",
    help="A model to convert: safetensors file, local diffusers folder or Hugging Face model id (with --huggingface)",
    type=str,
)
parser.add_argument("--lora-scale", default=1.0, help="Strenght of the LCM", type=float)
parser.add_argument(
    "--huggingface",
    action="store_true",
    help="Use Hugging Face models instead of safetensors models",
)
parser.add_argument(
    "--upload", action="store_true", help="Upload the new LCM model to Hugging Face"
)
parser.add_argument(
    "--no-half", action="store_true", help="Convert the new LCM model to FP32"
)
parser.add_argument(
    "--no-save", action="store_true", help="Don't save the new LCM model to local disk"
)
parser.add_argument("--sdxl", action="store_true", help="Use SDXL models")
parser.add_argument("--ssd-1b", action="store_true", help="Use SSD-1B models")
parser.add_argument(
    "--openvino",
    metavar="OUTPUT_DIR",
    help="Also convert the new LCM model to OpenVINO and save it to this folder (implies --no-half)",
    type=str,
)

args = parser.parse_args()

if args.openvino:
    if args.no_save:
        parser.error("--openvino needs the saved LCM model, remove --no-save")
    # The OpenVINO exporter can only load weights saved without the fp16 variant
    args.no_half = True

# gui.py shows the lines starting with "==> " as the current step
print("==> Loading model", flush=True)
is_local_folder = os.path.isdir(args.model)
if args.huggingface or is_local_folder:
    variant = "fp16"
    if is_local_folder and not glob(os.path.join(args.model, "unet", "*.fp16.*")):
        variant = None
    pipeline = AutoPipelineForText2Image.from_pretrained(
        args.model, torch_dtype=torch.float16, variant=variant
    )
else:
    if args.sdxl or args.ssd_1b:
        pipeline = StableDiffusionXLPipeline.from_single_file(args.model)
    else:
        pipeline = StableDiffusionPipeline.from_single_file(args.model)

print("==> Adding LCM LoRA", flush=True)
pipeline.scheduler = LCMScheduler.from_config(pipeline.scheduler.config)
if args.sdxl:
    lcm_lora = "latent-consistency/lcm-lora-sdxl"
elif args.ssd_1b:
    lcm_lora = "latent-consistency/lcm-lora-ssd-1b"
else:
    lcm_lora = "latent-consistency/lcm-lora-sdv1-5"
# The file name is needed to load the LoRA from the cache when offline
pipeline.load_lora_weights(lcm_lora, weight_name="pytorch_lora_weights.safetensors")
pipeline.fuse_lora(lora_scale=args.lora_scale)
# Remove the LoRA layers, the fused weights stay. Otherwise they are saved with the model
pipeline.unload_lora_weights()

# components = pipeline.components
# pipeline = LatentConsistencyModelPipeline(**components)

if args.no_half:
    pipeline = pipeline.to(dtype=torch.float32)
else:
    pipeline = pipeline.to(dtype=torch.float16)
print(pipeline)

save_path = f"models--local--{args.name}/snapshots/{args.name}"
if not args.no_save:
    print("==> Saving LCM model", flush=True)
    os.makedirs(f"models--local--{args.name}/snapshots")
    if args.no_half:
        pipeline.save_pretrained(save_path)
    else:
        pipeline.save_pretrained(save_path, variant="fp16")
if args.upload:
    print("==> Uploading LCM model", flush=True)
    if args.no_half:
        pipeline.push_to_hub(args.name)
    else:
        pipeline.push_to_hub(args.name, variant="fp16")

if args.openvino:
    print("==> Converting to OpenVINO", flush=True)
    from optimum.exporters.openvino import main_export

    is_sdxl = isinstance(pipeline, StableDiffusionXLPipeline)
    # Free the memory, the exporter loads the saved model again
    del pipeline
    main_export(
        save_path,
        output=args.openvino,
        task="stable-diffusion-xl" if is_sdxl else "stable-diffusion",
    )
    print(f"OpenVINO model saved to {args.openvino}")
