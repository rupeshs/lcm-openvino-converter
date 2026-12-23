# From https://github.com/vladmandic/automatic/blob/master/cli/lcm-convert.py

import gc
import os
import argparse
import shutil
from glob import glob
import torch
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
    AutoPipelineForText2Image,
    LCMScheduler,
)
from lora import TYPE_SD15, TYPE_SDXL, TYPE_SSD1B, LoraError, check_lora_file, get_lora_file
from npu import make_npu_model


def compress_weights(model_dir, weight_format):
    """Compresses the UNet and the text encoders of an OpenVINO model to INT8 or INT4.

    INT4 is only for the UNet, the text encoders use INT8. The VAE is small and is not compressed.
    """
    import nncf
    import openvino as ov

    core = ov.Core()
    for part in ("text_encoder", "text_encoder_2", "unet"):
        path = os.path.join(model_dir, part, "openvino_model.xml")
        if not os.path.isfile(path):
            continue
        if part == "unet" and weight_format == "int4":
            # The layer sizes of the UNet can not be divided by the default group size of 128.
            # Convolution layers do not support INT4, NNCF uses INT8 for them
            options = {"mode": nncf.CompressWeightsMode.INT4_SYM, "group_size": 64}
        else:
            options = {"mode": nncf.CompressWeightsMode.INT8_ASYM}
        model = nncf.compress_weights(core.read_model(path), **options)
        new_path = os.path.join(model_dir, part, "compressed.xml")
        ov.save_model(model, new_path)
        # The old file is in use until the model is deleted
        del model
        gc.collect()
        for extension in (".bin", ".xml"):
            os.replace(new_path[:-4] + extension, path[:-4] + extension)


parser = argparse.ArgumentParser("lcm_convert")
parser.add_argument("--name", help="Name of the new LCM model", type=str)
parser.add_argument(
    "--model",
    help="A model to convert: safetensors file, local diffusers folder or Hugging Face model id (with --huggingface)",
    type=str,
)
parser.add_argument(
    "--distill",
    choices=["lcm", "dmd2"],
    default="lcm",
    help="Few-step LoRA to merge: lcm (default) or dmd2 (SDXL only, non-commercial license)",
)
parser.add_argument(
    "--lora-scale", default=1.0, help="Strength of the LCM or DMD2 LoRA", type=float
)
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
    "--lora",
    help="Optional style or character LoRA: safetensors file or Hugging Face id (owner/name or owner/name/file.safetensors)",
    type=str,
)
parser.add_argument(
    "--lora-strength", default=0.8, help="Strength of the optional LoRA", type=float
)
parser.add_argument(
    "--openvino",
    metavar="OUTPUT_DIR",
    help="Also convert the new LCM model to OpenVINO and save it to this folder (implies --no-half)",
    type=str,
)
parser.add_argument(
    "--weight-format",
    choices=["fp32", "fp16", "int8", "int4"],
    help="Weight format of the OpenVINO model (default fp32, always fp16 with --npu)",
)
parser.add_argument(
    "--npu",
    action="store_true",
    help="Make the OpenVINO model for the Intel NPU (SD 1.5 only, 512x512 images)",
)

args = parser.parse_args()

if args.distill == "dmd2" and not args.sdxl:
    # DMD2 has a LoRA only for SDXL base. SSD-1B has a different UNet
    parser.error("--distill dmd2 is only for SDXL models, add --sdxl")

if args.npu:
    if not args.openvino:
        parser.error("--npu needs --openvino")
    if args.sdxl or args.ssd_1b:
        parser.error("--npu is only for SD 1.5 models")
    if args.weight_format not in (None, "fp16"):
        parser.error("--npu models always use fp16, remove --weight-format")
    args.weight_format = "fp16"
args.weight_format = args.weight_format or "fp32"

if args.openvino:
    if args.no_save:
        parser.error("--openvino needs the saved LCM model, remove --no-save")
    # The OpenVINO exporter can only load weights saved without the fp16 variant
    args.no_half = True

# gui.py shows the lines starting with "==> " as the current step
if args.lora:
    print("==> Checking LoRA", flush=True)
    try:
        lora_file = get_lora_file(args.lora)
        model_type = TYPE_SDXL if args.sdxl else TYPE_SSD1B if args.ssd_1b else TYPE_SD15
        check_lora_file(lora_file, model_type)
    except LoraError as error:
        raise SystemExit(f"Error: {error}")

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

if args.npu:
    unet_config = pipeline.unet.config
    # SD 2.x and SDXL have other text sizes, inpainting models have more input channels
    if unet_config.cross_attention_dim != 768 or unet_config.in_channels != 4:
        raise SystemExit("Error: Only SD 1.5 text to image models can be converted for the NPU.")

if args.lora:
    print("==> Adding LoRA", flush=True)
    # Loading a LoRA replaces the rules that transformers uses to name the saved weights.
    # Restore them, otherwise the text encoder is saved with wrong names and loads as random
    text_encoders = [
        encoder
        for encoder in (pipeline.text_encoder, getattr(pipeline, "text_encoder_2", None))
        if encoder is not None
    ]
    name_rules = [getattr(encoder, "_weight_conversions", None) for encoder in text_encoders]
    try:
        pipeline.load_lora_weights(
            os.path.dirname(os.path.abspath(lora_file)), weight_name=os.path.basename(lora_file)
        )
    except (ValueError, RuntimeError, KeyError) as error:
        raise SystemExit(f"Error: The LoRA does not fit this model. {str(error).splitlines()[0]}")
    if not pipeline.get_list_adapters().get("unet"):
        raise SystemExit("Error: The LoRA does not fit this model.")
    pipeline.fuse_lora(lora_scale=args.lora_strength)
    # Remove the LoRA layers, the fused weights stay
    pipeline.unload_lora_weights()
    for encoder, rules in zip(text_encoders, name_rules):
        encoder._weight_conversions = rules

# DMD2 also uses the LCM scheduler, so the model runs like an LCM model.
# Use it with 4 steps and guidance scale 1.0 (no CFG)
pipeline.scheduler = LCMScheduler.from_config(pipeline.scheduler.config)
if args.distill == "dmd2":
    print("==> Adding DMD2 LoRA", flush=True)
    repo, weight_name = "tianweiy/DMD2", "dmd2_sdxl_4step_lora_fp16.safetensors"
else:
    print("==> Adding LCM LoRA", flush=True)
    weight_name = "pytorch_lora_weights.safetensors"
    if args.sdxl:
        repo = "latent-consistency/lcm-lora-sdxl"
    elif args.ssd_1b:
        repo = "latent-consistency/lcm-lora-ssd-1b"
    else:
        repo = "latent-consistency/lcm-lora-sdv1-5"
# The file name is needed to load the LoRA from the cache when offline
pipeline.load_lora_weights(repo, weight_name=weight_name)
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
    from optimum.intel import OVConfig

    is_sdxl = isinstance(pipeline, StableDiffusionXLPipeline)
    # Free the memory, the exporter loads the saved model again
    del pipeline
    export_dir = os.path.join(args.openvino, "export-tmp") if args.npu else args.openvino
    main_export(
        save_path,
        output=export_dir,
        task="stable-diffusion-xl" if is_sdxl else "stable-diffusion",
        # Without this the exporter compresses large models, such as the SDXL UNet, to INT8
        ov_config=OVConfig(dtype="fp32" if args.weight_format == "fp32" else "fp16"),
    )
    if args.weight_format in ("int8", "int4"):
        print("==> Compressing weights", flush=True)
        compress_weights(args.openvino, args.weight_format)
    if args.npu:
        print("==> Preparing NPU model", flush=True)
        make_npu_model(export_dir, args.openvino)
        gc.collect()
        shutil.rmtree(export_dir)
    print(f"OpenVINO model saved to {args.openvino}")
