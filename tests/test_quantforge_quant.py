"""
Test suite for quantforge_quant module
"""

import pytest
import sys
from pathlib import Path
import torch
import torch.nn as nn
from unittest.mock import Mock, patch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from quantforge_quant import ALAQQuantizer, apply_alaq


class TestALAQQuantizer:
    """Test cases for ALAQ quantization module"""
    
    def test_alaq_quantizer_initialization(self):
        """Test that ALAQQuantizer initializes with default parameters"""
        quantizer = ALAQQuantizer()
        assert quantizer.important_threshold == 0.7
        assert quantizer.medium_threshold == 0.4
        assert quantizer.calibration_samples == 128
        assert quantizer.layer_importance == {}
        assert quantizer.layer_bit_widths == {}
    
    def test_alaq_quantizer_custom_thresholds(self):
        """Test that ALAQQuantizer accepts custom thresholds"""
        quantizer = ALAQQuantizer(
            important_threshold=0.8,
            medium_threshold=0.5,
            calibration_samples=256
        )
        assert quantizer.important_threshold == 0.8
        assert quantizer.medium_threshold == 0.5
        assert quantizer.calibration_samples == 256
    
    def test_assign_bit_widths_important(self):
        """Test bit width assignment for important layers"""
        quantizer = ALAQQuantizer()
        layer_importance = {"layer1": 0.8, "layer2": 0.9}
        bit_widths = quantizer.assign_bit_widths(layer_importance)
        assert bit_widths["layer1"] == 8
        assert bit_widths["layer2"] == 8
    
    def test_assign_bit_widths_medium(self):
        """Test bit width assignment for medium layers"""
        quantizer = ALAQQuantizer()
        layer_importance = {"layer1": 0.5, "layer2": 0.6}
        bit_widths = quantizer.assign_bit_widths(layer_importance)
        assert bit_widths["layer1"] == 6
        assert bit_widths["layer2"] == 6
    
    def test_assign_bit_widths_less_important(self):
        """Test bit width assignment for less important layers"""
        quantizer = ALAQQuantizer()
        layer_importance = {"layer1": 0.2, "layer2": 0.3}
        bit_widths = quantizer.assign_bit_widths(layer_importance)
        assert bit_widths["layer1"] == 4
        assert bit_widths["layer2"] == 4
    
    def test_assign_bit_widths_mixed(self):
        """Test bit width assignment for mixed importance"""
        quantizer = ALAQQuantizer()
        layer_importance = {
            "layer1": 0.8,  # important
            "layer2": 0.5,  # medium
            "layer3": 0.2   # less important
        }
        bit_widths = quantizer.assign_bit_widths(layer_importance)
        assert bit_widths["layer1"] == 8
        assert bit_widths["layer2"] == 6
        assert bit_widths["layer3"] == 4
    
    def test_quantize_layer_linear(self):
        """Test quantization of Linear layer"""
        quantizer = ALAQQuantizer()
        layer = nn.Linear(10, 5)
        quantized_layer, params = quantizer.quantize_layer(layer, 4)
        assert quantized_layer is not None
        assert "scale" in params
        assert "zero_point" in params
        assert "bit_width" in params
        assert params["bit_width"] == 4
    
    def test_quantize_layer_non_linear(self):
        """Test that non-Linear layers are returned unchanged"""
        quantizer = ALAQQuantizer()
        layer = nn.Conv2d(3, 6, 3)
        quantized_layer, params = quantizer.quantize_layer(layer, 4)
        assert quantized_layer is layer  # Should be same object
        assert params == {}
    
    def test_get_quantization_summary_empty(self):
        """Test quantization summary when no quantization has been done"""
        quantizer = ALAQQuantizer()
        summary = quantizer.get_quantization_summary()
        assert summary == {}
    
    def test_get_quantization_summary_with_data(self):
        """Test quantization summary with bit width data"""
        quantizer = ALAQQuantizer()
        quantizer.layer_bit_widths = {
            "layer1": 8,
            "layer2": 6,
            "layer3": 4,
            "layer4": 8
        }
        summary = quantizer.get_quantization_summary()
        assert summary["total_layers"] == 4
        assert summary["bit_width_distribution"][8] == 2
        assert summary["bit_width_distribution"][6] == 1
        assert summary["bit_width_distribution"][4] == 1
        assert summary["important_layers"] == 2
        assert summary["medium_layers"] == 1
        assert summary["less_important_layers"] == 1
    
    def test_apply_alaq_function(self):
        """Test apply_alaq convenience function"""
        model = nn.Linear(10, 5)
        calibration_data = torch.randn(32, 10)
        quantized_model, summary = apply_alaq(model, calibration_data)
        assert quantized_model is not None
        assert summary is not None
        assert isinstance(summary, dict)
