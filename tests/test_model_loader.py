"""
Test suite for model_loader module
"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from model_loader import (
    list_supported_models,
    validate_model_id,
    SUPPORTED_MODELS,
    MODEL_WHITELIST
)


class TestModelLoader:
    """Test cases for model loader module"""
    
    def test_list_supported_models_returns_list(self):
        """Test that list_supported_models returns a list"""
        models = list_supported_models()
        assert isinstance(models, list)
    
    def test_list_supported_models_has_correct_count(self):
        """Test that list_supported_models returns correct number of models"""
        models = list_supported_models()
        assert len(models) == 3
    
    def test_list_supported_models_has_required_fields(self):
        """Test that each model has required fields"""
        models = list_supported_models()
        for model in models:
            assert "model_id" in model
            assert "name" in model
            assert "family" in model
            assert "params" in model
            assert "context_length" in model
    
    def test_list_supported_models_includes_llama(self):
        """Test that Meta-Llama-3-8B is in supported models"""
        models = list_supported_models()
        model_ids = [m["model_id"] for m in models]
        assert "meta-llama/Meta-Llama-3-8B" in model_ids
    
    def test_list_supported_models_includes_mistral(self):
        """Test that Mistral-7B is in supported models"""
        models = list_supported_models()
        model_ids = [m["model_id"] for m in models]
        assert "mistralai/Mistral-7B-v0.1" in model_ids
    
    def test_list_supported_models_includes_gemma(self):
        """Test that Gemma-7B is in supported models"""
        models = list_supported_models()
        model_ids = [m["model_id"] for m in models]
        assert "google/gemma-7b" in model_ids
    
    def test_validate_model_id_valid_llama(self):
        """Test validation of valid Meta-Llama-3-8B model ID"""
        assert validate_model_id("meta-llama/Meta-Llama-3-8B") == True
    
    def test_validate_model_id_valid_mistral(self):
        """Test validation of valid Mistral-7B model ID"""
        assert validate_model_id("mistralai/Mistral-7B-v0.1") == True
    
    def test_validate_model_id_valid_gemma(self):
        """Test validation of valid Gemma-7B model ID"""
        assert validate_model_id("google/gemma-7b") == True
    
    def test_validate_model_id_invalid_model(self):
        """Test validation of invalid model ID"""
        assert validate_model_id("invalid/model/name") == False
    
    def test_validate_model_id_empty_string(self):
        """Test validation of empty string"""
        assert validate_model_id("") == False
    
    def test_supported_models_dict_structure(self):
        """Test that SUPPORTED_MODELS has correct structure"""
        assert isinstance(SUPPORTED_MODELS, dict)
        assert len(SUPPORTED_MODELS) == 3
    
    def test_model_whitelist_is_list(self):
        """Test that MODEL_WHITELIST is a list"""
        assert isinstance(MODEL_WHITELIST, list)
    
    def test_model_whitelist_matches_supported_models(self):
        """Test that whitelist matches supported models keys"""
        assert set(MODEL_WHITELIST) == set(SUPPORTED_MODELS.keys())
    
    def test_model_whitelist_has_correct_count(self):
        """Test that whitelist has correct number of models"""
        assert len(MODEL_WHITELIST) == 3
