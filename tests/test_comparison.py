"""
Test suite for comparison module
"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from comparison import ComparisonEngine, ComparisonMetrics


class TestComparisonEngine:
    """Test cases for comparison engine module"""
    
    def test_comparison_engine_initialization(self):
        """Test that ComparisonEngine initializes correctly"""
        engine = ComparisonEngine()
        assert engine.results_dir.exists()
    
    def test_supported_methods_list(self):
        """Test that SUPPORTED_METHODS contains expected methods"""
        assert "GPTQ" in ComparisonEngine.SUPPORTED_METHODS
        assert "AWQ" in ComparisonEngine.SUPPORTED_METHODS
        assert "QLoRA" in ComparisonEngine.SUPPORTED_METHODS
        assert "ALAQ" in ComparisonEngine.SUPPORTED_METHODS
    
    def test_supported_methods_count(self):
        """Test that SUPPORTED_METHODS has correct count"""
        assert len(ComparisonEngine.SUPPORTED_METHODS) == 4
    
    def test_comparison_metrics_dataclass(self):
        """Test that ComparisonMetrics dataclass works correctly"""
        metrics = ComparisonMetrics(
            model_id="test-model",
            quantization_method="GPTQ",
            bit_width=4,
            model_size_mb=7500.0,
            vram_usage_mb=8000.0,
            inference_speed_tokens_per_sec=150.0,
            latency_ms=30.0,
            accuracy=0.85,
            perplexity=12.5
        )
        assert metrics.model_id == "test-model"
        assert metrics.quantization_method == "GPTQ"
        assert metrics.bit_width == 4
    
    def test_comparison_metrics_optional_fields(self):
        """Test that ComparisonMetrics optional fields can be None"""
        metrics = ComparisonMetrics(
            model_id="test-model",
            quantization_method="GPTQ",
            bit_width=4,
            model_size_mb=7500.0,
            vram_usage_mb=8000.0,
            inference_speed_tokens_per_sec=150.0,
            latency_ms=30.0
        )
        assert metrics.accuracy is None
        assert metrics.perplexity is None
    
    def test_comparison_metrics_to_dict(self):
        """Test that ComparisonMetrics to_dict method works"""
        metrics = ComparisonMetrics(
            model_id="test-model",
            quantization_method="GPTQ",
            bit_width=4,
            model_size_mb=7500.0,
            vram_usage_mb=8000.0,
            inference_speed_tokens_per_sec=150.0,
            latency_ms=30.0,
            accuracy=0.85,
            perplexity=12.5
        )
        metrics_dict = metrics.to_dict()
        assert isinstance(metrics_dict, dict)
        assert metrics_dict["model_id"] == "test-model"
        assert metrics_dict["accuracy"] == 0.85
    
    def test_compare_methods_requires_at_least_two(self):
        """Test that compare_methods requires at least 2 methods"""
        engine = ComparisonEngine()
        metrics = ComparisonMetrics(
            model_id="test-model",
            quantization_method="GPTQ",
            bit_width=4,
            model_size_mb=7500.0,
            vram_usage_mb=8000.0,
            inference_speed_tokens_per_sec=150.0,
            latency_ms=30.0
        )
        with pytest.raises(ValueError, match="At least 2 methods"):
            engine.compare_methods([metrics])
    
    def test_compare_methods_with_two_methods(self):
        """Test that compare_methods works with 2 methods"""
        engine = ComparisonEngine()
        metrics1 = ComparisonMetrics(
            model_id="test-model",
            quantization_method="GPTQ",
            bit_width=4,
            model_size_mb=7500.0,
            vram_usage_mb=8000.0,
            inference_speed_tokens_per_sec=150.0,
            latency_ms=30.0
        )
        metrics2 = ComparisonMetrics(
            model_id="test-model",
            quantization_method="AWQ",
            bit_width=4,
            model_size_mb=7800.0,
            vram_usage_mb=8200.0,
            inference_speed_tokens_per_sec=140.0,
            latency_ms=32.0
        )
        comparison = engine.compare_methods([metrics1, metrics2])
        assert "model_id" in comparison
        assert "methods" in comparison
        assert "analysis" in comparison
        assert len(comparison["methods"]) == 2
