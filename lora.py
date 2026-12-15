"""Finds an optional style or character LoRA and checks that it fits the model."""

import json
import os
import re
import struct

TYPE_SD15 = "SD 1.5"
TYPE_SDXL = "SDXL"
TYPE_SSD1B = "SSD-1B"

# Size of the text embeddings that the attention layers of a model use
TYPE_OF_TEXT_SIZE = {768: TYPE_SD15, 1024: "SD 2.x", 2048: TYPE_SDXL}
TEXT_LAYER = re.compile(r"attn2.*to_k.*lora[._](down|A)\b")
UNSUPPORTED_LAYER = re.compile(r"\.(hada_|lokr_|oft_)")
HUB_LORA = re.compile(r"([\w.-]+/[\w.-]+)(?:/(.+\.safetensors))?")


class LoraError(Exception):
    """The message is shown to the user."""


def read_safetensors_header(path):
    """Returns the tensor names and shapes without loading the file."""
    with open(path, "rb") as file:
        (size,) = struct.unpack("<Q", file.read(8))
        if size > 100_000_000:
            raise ValueError("Not a safetensors file")
        return json.loads(file.read(size))


def parse_hub_lora(lora):
    """Splits owner/name, owner/name/file.safetensors or a Hugging Face link.

    Returns (repo, file), file is None if it is not given. Returns None for other text.
    """
    lora = re.sub(r"^https://huggingface\.co/", "", lora.strip()).split("?")[0].rstrip("/")
    lora = re.sub(r"/(blob|resolve)/main/", "/", lora)
    lora = re.sub(r"/tree/main$", "", lora)
    match = HUB_LORA.fullmatch(lora)
    # folder/file.safetensors is a file that does not exist
    if not match or match.group(1).endswith(".safetensors"):
        return None
    return match.groups()


def check_lora_file(path, model_type):
    """Raises LoraError if the LoRA file does not fit the model type."""
    if model_type == TYPE_SSD1B:
        raise LoraError("A LoRA can not be added to SSD-1B models.")
    try:
        header = read_safetensors_header(path)
        text_layers = [header[name] for name in header if TEXT_LAYER.search(name)]
        lora_type = TYPE_OF_TEXT_SIZE.get(text_layers[0]["shape"][1]) if text_layers else None
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error):
        raise LoraError("The LoRA is not a valid .safetensors file.") from None
    if any(UNSUPPORTED_LAYER.search(name) for name in header):
        raise LoraError("This LoRA uses a LyCORIS format (LoHa, LoKr or OFT) that is not supported.")
    if lora_type is None:
        raise LoraError(f"This is not a LoRA for {model_type} models.")
    if lora_type != model_type:
        raise LoraError(f"This LoRA is for {lora_type} models, but the model type is {model_type}.")


def get_lora_file(lora):
    """Returns the path of a LoRA file, downloads it if it is on Hugging Face."""
    if os.path.isfile(lora):
        return lora
    hub_lora = parse_hub_lora(lora)
    if not hub_lora:
        raise LoraError(f"LoRA file not found: {lora}")

    from huggingface_hub import hf_hub_download, list_repo_files
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    repo, file = hub_lora
    try:
        if not file:
            files = [name for name in list_repo_files(repo) if name.endswith(".safetensors")]
            if not files:
                raise LoraError(f"{repo} has no .safetensors file.")
            if len(files) > 1:
                raise LoraError(
                    f"{repo} has more than one LoRA file, enter one of them, "
                    f"for example {repo}/{files[0]}"
                )
            file = files[0]
        return hf_hub_download(repo, file)
    except LoraError:
        raise
    except (RepositoryNotFoundError, EntryNotFoundError):
        raise LoraError(f"LoRA not found on Hugging Face: {lora}") from None
    except Exception as error:
        reason = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
        raise LoraError(f"Could not get the LoRA {lora} from Hugging Face. {reason}") from None
