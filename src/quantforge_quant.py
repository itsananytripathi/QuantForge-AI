"""
QuantForge Quantization Module - Adaptive Layer-Aware Quantization (ALAQ)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any
import numpy as np


class ALAQQuantizer:
    """
    Adaptive Layer-Aware Quantization (ALAQ)
    
    ALAQ dynamically assigns bit-widths based on layer importance:
    - Important layers → 8-bit quantization
    - Medium layers → 6-bit quantization
    - Less important layers → 4-bit quantization
    
    Layer importance is determined through sensitivity analysis during calibration.
    """
    
    def __init__(
        self,
        important_threshold: float = 0.7,
        medium_threshold: float = 0.4,
        calibration_samples: int = 128
    ):
        """
        Initialize ALAQ quantizer.
        
        Args:
            important_threshold: Sensitivity threshold for important layers (0-1)
            medium_threshold: Sensitivity threshold for medium layers (0-1)
            calibration_samples: Number of samples for calibration
        """
        self.important_threshold = important_threshold
        self.medium_threshold = medium_threshold
        self.calibration_samples = calibration_samples
        self.layer_importance = {}
        self.layer_bit_widths = {}
        
    def analyze_layer_importance(
        self,
        model: nn.Module,
        calibration_data: torch.Tensor
    ) -> Dict[str, float]:
        """
        Analyze importance of each layer through sensitivity analysis.
        
        Args:
            model: The model to analyze
            calibration_data: Calibration data for sensitivity analysis
            
        Returns:
            Dictionary mapping layer names to importance scores (0-1)
        """
        model.eval()
        layer_importance = {}
        
        # Collect layer outputs
        hooks = []
        layer_outputs = {}
        layer_names = []
        
        def get_hook(name):
            def hook(module, input, output):
                layer_outputs[name] = output.detach()
            return hook
        
        # Register forward hooks for all linear layers
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                hook = module.register_forward_hook(get_hook(name))
                hooks.append(hook)
                layer_names.append(name)
        
        # Forward pass with calibration data
        with torch.no_grad():
            _ = model(calibration_data)
        
        # Calculate importance based on output statistics
        for name in layer_names:
            if name in layer_outputs:
                output = layer_outputs[name]
                # Importance based on output magnitude and variance
                importance = torch.mean(torch.abs(output)).item() + torch.std(output).item()
                # Normalize to 0-1 range
                layer_importance[name] = min(importance / 10.0, 1.0)
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        self.layer_importance = layer_importance
        return layer_importance
    
    def assign_bit_widths(self, layer_importance: Dict[str, float]) -> Dict[str, int]:
        """
        Assign bit-widths to layers based on importance.
        
        Args:
            layer_importance: Dictionary of layer importance scores
            
        Returns:
            Dictionary mapping layer names to bit-widths
        """
        layer_bit_widths = {}
        
        for name, importance in layer_importance.items():
            if importance >= self.important_threshold:
                bit_width = 8
            elif importance >= self.medium_threshold:
                bit_width = 6
            else:
                bit_width = 4
            layer_bit_widths[name] = bit_width
        
        self.layer_bit_widths = layer_bit_widths
        return layer_bit_widths
    
    def quantize_layer(
        self,
        layer: nn.Module,
        bit_width: int,
        calibration_data: Optional[torch.Tensor] = None
    ) -> Tuple[nn.Module, Dict[str, torch.Tensor]]:
        """
        Quantize a single layer to specified bit-width.
        
        Args:
            layer: The layer to quantize
            bit_width: Target bit-width (4, 6, or 8)
            calibration_data: Calibration data for the layer
            
        Returns:
            Tuple of (quantized layer, quantization parameters)
        """
        if not isinstance(layer, nn.Linear):
            return layer, {}
        
        weight = layer.weight.data.clone()
        
        # Calculate scale and zero point
        weight_min = weight.min()
        weight_max = weight.max()
        
        scale = (weight_max - weight_min) / (2**bit_width - 1)
        zero_point = -weight_min / scale
        
        # Quantize
        quantized_weight = torch.clamp(
            torch.round(weight / scale + zero_point),
            0,
            2**bit_width - 1
        )
        
        # Dequantize for inference
        dequantized_weight = (quantized_weight - zero_point) * scale
        
        # Update layer weight
        layer.weight.data = dequantized_weight.to(weight.dtype)
        
        quant_params = {
            'scale': scale,
            'zero_point': zero_point,
            'bit_width': bit_width
        }
        
        return layer, quant_params
    
    def quantize_model(
        self,
        model: nn.Module,
        calibration_data: torch.Tensor
    ) -> Tuple[nn.Module, Dict[str, Dict[str, torch.Tensor]]]:
        """
        Apply ALAQ quantization to the entire model.
        
        Args:
            model: The model to quantize
            calibration_data: Calibration data for importance analysis
            
        Returns:
            Tuple of (quantized model, quantization parameters for each layer)
        """
        # Analyze layer importance
        layer_importance = self.analyze_layer_importance(model, calibration_data)
        
        # Assign bit-widths
        layer_bit_widths = self.assign_bit_widths(layer_importance)
        
        # Quantize each layer
        quant_params = {}
        
        for name, module in model.named_modules():
            if name in layer_bit_widths:
                bit_width = layer_bit_widths[name]
                quantized_module, params = self.quantize_layer(module, bit_width)
                quant_params[name] = params
        
        return model, quant_params
    
    def get_quantization_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the quantization configuration.
        
        Returns:
            Dictionary containing quantization statistics
        """
        if not self.layer_bit_widths:
            return {}
        
        bit_width_counts = {4: 0, 6: 0, 8: 0}
        for bit_width in self.layer_bit_widths.values():
            bit_width_counts[bit_width] += 1
        
        total_layers = len(self.layer_bit_widths)
        
        summary = {
            'total_layers': total_layers,
            'bit_width_distribution': bit_width_counts,
            'important_layers': bit_width_counts[8],
            'medium_layers': bit_width_counts[6],
            'less_important_layers': bit_width_counts[4],
            'thresholds': {
                'important': self.important_threshold,
                'medium': self.medium_threshold
            }
        }
        
        return summary


def apply_alaq(
    model: nn.Module,
    calibration_data: torch.Tensor,
    important_threshold: float = 0.7,
    medium_threshold: float = 0.4,
    calibration_samples: int = 128
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Convenience function to apply ALAQ quantization.
    
    Args:
        model: The model to quantize
        calibration_data: Calibration data for importance analysis
        important_threshold: Sensitivity threshold for important layers
        medium_threshold: Sensitivity threshold for medium layers
        calibration_samples: Number of samples for calibration
        
    Returns:
        Tuple of (quantized model, quantization summary)
    """
    quantizer = ALAQQuantizer(
        important_threshold=important_threshold,
        medium_threshold=medium_threshold,
        calibration_samples=calibration_samples
    )
    
    quantized_model, quant_params = quantizer.quantize_model(model, calibration_data)
    summary = quantizer.get_quantization_summary()
    
    return quantized_model, summary
