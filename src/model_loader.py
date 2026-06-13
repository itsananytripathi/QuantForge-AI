"""
Model Loader Module - HuggingFace Integration
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import logging
from typing import Dict, List, Optional, Tuple

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


SUPPORTED_MODELS = {
    "meta-llama/Meta-Llama-3-8B": {
        "name": "Meta-Llama-3-8B",
        "family": "llama",
        "params": "8B",
        "context_length": 8192
    },
    "mistralai/Mistral-7B-v0.1": {
        "name": "Mistral-7B",
        "family": "mistral",
        "params": "7B",
        "context_length": 32768
    },
    "google/gemma-7b": {
        "name": "Gemma-7B",
        "family": "gemma",
        "params": "7B",
        "context_length": 8192
    }
}

# Whitelist of allowed model IDs for security
MODEL_WHITELIST = list(SUPPORTED_MODELS.keys())


def list_supported_models() -> List[Dict[str, str]]:
    """
    List all supported models with their metadata.
    
    Returns:
        List of model dictionaries containing model_id, name, family, params, and context_length
    """
    models = []
    for model_id, metadata in SUPPORTED_MODELS.items():
        models.append({
            "model_id": model_id,
            **metadata
        })
    logger.info(f"Listed {len(models)} supported models")
    return models


def validate_model_id(model_id: str) -> bool:
    """
    Validate that a model ID is in the whitelist.
    
    Args:
        model_id: HuggingFace model identifier to validate
        
    Returns:
        True if model is whitelisted, False otherwise
    """
    is_valid = model_id in MODEL_WHITELIST
    if not is_valid:
        logger.warning(f"Model ID '{model_id}' is not in the whitelist")
    else:
        logger.info(f"Model ID '{model_id}' validated successfully")
    return is_valid


def load_model(
    model_id: str,
    device_map: str = "auto",
    torch_dtype: torch.dtype = torch.float16,
    trust_remote_code: bool = False,
    **kwargs
) -> AutoModelForCausalLM:
    """
    Load a model from HuggingFace.
    
    Args:
        model_id: HuggingFace model identifier
        device_map: Device mapping strategy (auto, cpu, cuda)
        torch_dtype: PyTorch data type for the model
        trust_remote_code: Whether to trust remote code (default: False for security)
        **kwargs: Additional arguments to pass to AutoModelForCausalLM
        
    Returns:
        Loaded model
        
    Raises:
        ValueError: If model_id is not in the whitelist
        RuntimeError: If model loading fails
    """
    # Validate model ID against whitelist
    if not validate_model_id(model_id):
        raise ValueError(
            f"Model '{model_id}' is not supported or not in the security whitelist. "
            f"Supported models: {MODEL_WHITELIST}. "
            f"For security reasons, only whitelisted models can be loaded."
        )
    
    logger.info(f"Loading model: {model_id} with device_map={device_map}, dtype={torch_dtype}")
    
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map=device_map,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            **kwargs
        )
        logger.info(f"Successfully loaded model: {model_id}")
        return model
    except Exception as e:
        logger.error(f"Failed to load model '{model_id}': {str(e)}")
        raise RuntimeError(
            f"Failed to load model '{model_id}'. "
            f"Error: {str(e)}. "
            f"Please ensure the model is accessible and you have sufficient memory."
        ) from e


def load_tokenizer(
    model_id: str,
    trust_remote_code: bool = False,
    **kwargs
) -> AutoTokenizer:
    """
    Load a tokenizer from HuggingFace.
    
    Args:
        model_id: HuggingFace model identifier
        trust_remote_code: Whether to trust remote code (default: False for security)
        **kwargs: Additional arguments to pass to AutoTokenizer
        
    Returns:
        Loaded tokenizer
        
    Raises:
        ValueError: If model_id is not in the whitelist
        RuntimeError: If tokenizer loading fails
    """
    # Validate model ID against whitelist
    if not validate_model_id(model_id):
        raise ValueError(
            f"Model '{model_id}' is not supported or not in the security whitelist. "
            f"Supported models: {MODEL_WHITELIST}. "
            f"For security reasons, only whitelisted models can be loaded."
        )
    
    logger.info(f"Loading tokenizer for model: {model_id}")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=trust_remote_code,
            **kwargs
        )
        
        # Set pad token if not present
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            logger.info(f"Set pad_token to eos_token for model: {model_id}")
        
        logger.info(f"Successfully loaded tokenizer for model: {model_id}")
        return tokenizer
    except Exception as e:
        logger.error(f"Failed to load tokenizer for '{model_id}': {str(e)}")
        raise RuntimeError(
            f"Failed to load tokenizer for '{model_id}'. "
            f"Error: {str(e)}. "
            f"Please ensure the model is accessible."
        ) from e


def load_model_and_tokenizer(
    model_id: str,
    device_map: str = "auto",
    torch_dtype: torch.dtype = torch.float16,
    trust_remote_code: bool = False,
    **kwargs
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load both model and tokenizer from HuggingFace.
    
    Args:
        model_id: HuggingFace model identifier
        device_map: Device mapping strategy
        torch_dtype: PyTorch data type for the model
        trust_remote_code: Whether to trust remote code (default: False for security)
        **kwargs: Additional arguments
        
    Returns:
        Tuple of (model, tokenizer)
        
    Raises:
        ValueError: If model_id is not in the whitelist
        RuntimeError: If loading fails
    """
    logger.info(f"Loading model and tokenizer for: {model_id}")
    
    try:
        model = load_model(model_id, device_map, torch_dtype, trust_remote_code, **kwargs)
        tokenizer = load_tokenizer(model_id, trust_remote_code, **kwargs)
        logger.info(f"Successfully loaded model and tokenizer for: {model_id}")
        return model, tokenizer
    except Exception as e:
        logger.error(f"Failed to load model and tokenizer for '{model_id}': {str(e)}")
        raise


def get_model_info(model_id: str) -> Dict[str, str]:
    """
    Get metadata for a specific model.
    
    Args:
        model_id: HuggingFace model identifier
        
    Returns:
        Dictionary with model metadata
        
    Raises:
        ValueError: If model_id is not in the whitelist
    """
    # Validate model ID against whitelist
    if not validate_model_id(model_id):
        raise ValueError(
            f"Model '{model_id}' is not supported or not in the security whitelist. "
            f"Supported models: {MODEL_WHITELIST}. "
            f"For security reasons, only whitelisted models can be accessed."
        )
    
    logger.info(f"Retrieved model info for: {model_id}")
    
    return {
        "model_id": model_id,
        **SUPPORTED_MODELS[model_id]
    }
