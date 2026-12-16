"""Common functions to use with transformer LLMs."""
import re
import logging
from pathlib import Path

import torch
from litellm import utils as litellm_utils
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer


def is_litellm_model(model_name: str, *, check_provider_endpoint: bool = False) -> bool:
    """Check if a model name is a valid litellm model."""
    try:
        valid_litellm_models = litellm_utils.get_valid_models(check_provider_endpoint=check_provider_endpoint)
    except Exception as e:
        logging.error(f"Error checking if model {model_name} is a valid litellm model: {e}")
        return False

    return model_name in valid_litellm_models


def resolve_model_name_or_path(
    model_name: str,
    *,
    models_dir: Path | None = None,
    check_provider_endpoint: bool = False,
) -> str:
    """Resolve a model name (could be an HF model name, a local path, or an API model).

    Parameters
    ----------
    model_name : str
        Model name or local path to the model folder.
    models_dir : Path | None
        Directory to load local models from. Only one of `models_dir` or `cache_dir`
        should be provided.
    check_provider_endpoint : bool
        Whether to check if the model is a valid litellm model.

    Returns
    -------
    model_name_or_path : str
        The resolved model name or path.
    """
    # Case 1: Model is a valid litellm model available through an API
    if is_litellm_model(model_name, check_provider_endpoint=check_provider_endpoint):
        return model_name

    # Case 2: Model name is a local path
    elif models_dir is not None:
        model_path = get_model_folder_path(model_name, root_dir=models_dir)
        if model_path.exists():
            return model_path.as_posix()
        else:
            raise FileNotFoundError(f"Model path {model_path} does not exist.")

    # Case 3: Model name is a huggingface transformer ID
    else:
        return model_name


def get_model_folder_path(model_name: str, root_dir: str | Path) -> Path:
    """Returns the folder where the model is saved."""
    folder_name = model_name.replace("/", "--")
    return (Path(root_dir) / folder_name).resolve()


def add_pad_token(tokenizer):
    """Add a pad token to the model and tokenizer if it doesn't already exist.

    Here we're using the end-of-sentence token as the pad token. Both the model
    weights and tokenizer vocabulary are untouched.

    Another possible way would be to add a new token `[PAD]` to the tokenizer
    and update the tokenizer vocabulary and model weight embeddings accordingly.
    The embedding for the new pad token would be the average of all other
    embeddings.
    """
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': tokenizer.eos_token})


def is_bf16_compatible() -> bool:
    """Checks if the current environment is bfloat16 compatible."""
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def load_model_tokenizer(model_name_or_path: str | Path, **kwargs) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load a model and tokenizer from the given local path (or using the model name).

    Parameters
    ----------
    model_name_or_path : str | Path
        Model name or local path to the model folder.
    kwargs : dict
        Additional keyword arguments to pass to the model `from_pretrained` call.

    Returns
    -------
    tuple[AutoModelForCausalLM, AutoTokenizer]
        The loaded model and tokenizer, respectively.
    """
    logging.info(f"Loading model '{model_name_or_path}'")

    # Load tokenizer from disk
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    tokenizer.padding_side = "left"  # Set padding to left side for causal models

    # Set default keyword arguments for loading the pretrained model
    model_kwargs = dict(
        torch_dtype=torch.bfloat16 if is_bf16_compatible() else torch.float16,
        trust_remote_code=True,
        device_map="auto",
    )
    model_kwargs.update(kwargs)

    # Load model from disk
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        **model_kwargs,
    )

    # Add pad token to the tokenizer if it doesn't already exist
    add_pad_token(tokenizer)

    # Add pad token to model generation config
    model.generation_config.pad_token_id = model.generation_config.eos_token_id
    if isinstance(model.generation_config.pad_token_id, list):
        model.generation_config.pad_token_id = model.generation_config.eos_token_id[-1]

    # Move model to the correct device
    if torch.backends.mps.is_available():
        print("Moving model to device: mps")
        model.to("mps")

    return model, tokenizer


def get_best_model_device() -> str:
    """Get the best device for the torch model."""
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    return device


def load_sentence_transformer_model(
    model_name_or_path: str,
    *,
    cache_dir: Path | None = None,
    **kwargs,
) -> SentenceTransformer:
    """Load a sentence transformer model from the given local path (or using the model name)."""

    # cuDNN SDPA backend (default in torch 2.11) cannot build a plan for the
    # long embedding-batch shapes on Blackwell (B200) + cuDNN 9.x:
    # `cudnn_frontend Error: No valid execution plans built` (seen with
    # Qwen3-Embedding-8B). Workaround:
    # disable cuDNN SDPA so torch falls back to its flash / mem-efficient kernels
    # (numerically equivalent). Guarded for CI torch stubs / older torch builds.
    try:
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    except AttributeError:
        pass

    # Load model from disk
    logging.info(f"Loading sentence transformer model: {model_name_or_path}")
    model = SentenceTransformer(model_name_or_path, cache_folder=cache_dir, **kwargs)

    # Move model to the correct device
    device = get_best_model_device()
    if model.device.type != device:
        logging.info(f"Moving model to device: {device}")
        model.to(device)

    return model


def cleanup_llm_response(response: str) -> str:
    """Clean-up a response from the LLM.

    This function removes the "assistant" role prefix and any trailing whitespace.
    """
    assistant_prefix_pattern = re.compile(r"^\s*(?i:assistant)\s*:?\s*", re.UNICODE)
    return assistant_prefix_pattern.sub("", response.strip(), count=1).strip()
