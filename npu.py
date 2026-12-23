"""Makes a static shape OpenVINO model for the Intel NPU from an exported SD 1.5 model.

The result has the same layout as rupeshs/sd15-lcm-square-openvino-int8, which is what the
NPU pipeline of FastSD CPU loads: unet.xml, text_encoder.xml, vae_decoder.xml, vae_encoder.xml
and the tokenizer files in one folder.
"""

import os
import shutil

IMAGE_SIZE = 512
LATENT_SIZE = IMAGE_SIZE // 8
TOKENS = 77
TEXT_SIZE = 768
GUIDANCE_SIZE = 256

# The NPU can not run dynamic shapes. The batch size is 1, because LCM runs without CFG.
# FastSD CPU passes the inputs by position, so the order is important
INPUT_SHAPES = {
    "text_encoder": {"input_ids": [1, TOKENS]},
    "unet": {
        "sample": [1, 4, LATENT_SIZE, LATENT_SIZE],
        "timestep": [1],
        "encoder_hidden_states": [1, TOKENS, TEXT_SIZE],
        "timestep_cond": [1, GUIDANCE_SIZE],
    },
    "vae_decoder": {"latent_sample": [1, 4, LATENT_SIZE, LATENT_SIZE]},
    "vae_encoder": {"sample": [1, 3, IMAGE_SIZE, IMAGE_SIZE]},
}


def add_unused_input(model, name, shape):
    import numpy as np
    from openvino import opset13

    parameter = opset13.parameter(shape, np.float32, name=name)
    parameter.output(0).set_names({name})
    model.add_parameters([parameter])
    model.validate_nodes_and_infer_types()


def make_npu_model(export_dir, output_dir):
    """Converts the diffusers style OpenVINO model in export_dir and saves it to output_dir."""
    import openvino as ov

    core = ov.Core()
    os.makedirs(output_dir, exist_ok=True)
    for part, shapes in INPUT_SHAPES.items():
        model = core.read_model(os.path.join(export_dir, part, "openvino_model.xml"))
        names = [model_input.get_any_name() for model_input in model.inputs]
        # Only models with guidance distillation have this input, a merged LCM-LoRA does not
        # add it. FastSD CPU always passes it
        if part == "unet" and "timestep_cond" not in names:
            add_unused_input(model, "timestep_cond", shapes["timestep_cond"])
            names.append("timestep_cond")
        if names != list(shapes):
            raise RuntimeError(f"Unexpected inputs of the {part}: {', '.join(names)}")
        model.reshape(shapes)
        if model.is_dynamic():
            raise RuntimeError(f"The {part} still has dynamic shapes")
        ov.save_model(model, os.path.join(output_dir, f"{part}.xml"), compress_to_fp16=True)
        # The exported file is in use until the model is deleted
        del model
    shutil.copytree(os.path.join(export_dir, "tokenizer"), output_dir, dirs_exist_ok=True)
