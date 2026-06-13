"""
Test suite for benchmark module
"""

import pytest
import sys
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from benchmark import BenchmarkEngine, BenchmarkResult


class TestBenchmarkEngine:
    """Test cases for benchmark engine module"""
    
    def test_benchmark_engine_initialization(self):
        """Test that BenchmarkEngine initializes correctly"""
        engine = BenchmarkEngine()
        assert engine.results_dir.exists()
        assert engine.cache_dir.exists()
        assert engine.cache_hits == 0
        assert engine.cache_misses == 0
    
    def test_benchmark_engine_custom_cache_dir(self):
        """Test that BenchmarkEngine accepts custom cache directory"""
        engine = BenchmarkEngine(cache_dir="./custom_cache")
        assert "custom_cache" in str(engine.cache_dir)
    
    def test_cache_stats_initial(self):
        """Test that initial cache stats are correct"""
        engine = BenchmarkEngine()
        stats = engine.get_cache_stats()
        assert stats["cache_hits"] == 0
        assert stats["cache_misses"] == 0
        assert stats["total_requests"] == 0
        assert stats["hit_rate_percent"] == 0
    
    def test_cache_stats_after_hit(self):
        """Test cache stats after a cache hit"""
        engine = BenchmarkEngine()
        engine.cache_hits = 5
        stats = engine.get_cache_stats()
        assert stats["cache_hits"] == 5
        assert stats["total_requests"] == 5
        assert stats["hit_rate_percent"] == 100.0
    
    def test_cache_stats_after_miss(self):
        """Test cache stats after a cache miss"""
        engine = BenchmarkEngine()
        engine.cache_misses = 3
        stats = engine.get_cache_stats()
        assert stats["cache_misses"] == 3
        assert stats["total_requests"] == 3
        assert stats["hit_rate_percent"] == 0.0
    
    def test_cache_stats_mixed(self):
        """Test cache stats with mixed hits and misses"""
        engine = BenchmarkEngine()
        engine.cache_hits = 7
        engine.cache_misses = 3
        stats = engine.get_cache_stats()
        assert stats["cache_hits"] == 7
        assert stats["cache_misses"] == 3
        assert stats["total_requests"] == 10
        assert stats["hit_rate_percent"] == 70.0
    
    def test_benchmark_result_dataclass(self):
        """Test that BenchmarkResult dataclass works correctly"""
        result = BenchmarkResult(
            model_id="test-model",
            quantization_method="FP16",
            bit_width=16,
            dataset="wikitext",
            perplexity=10.5,
            latency_ms=45.2,
            throughput_tokens_per_sec=100.0,
            vram_usage_mb=16000.0,
            model_size_mb=15000.0,
            timestamp="2024-01-01T00:00:00"
        )
        assert result.model_id == "test-model"
        assert result.quantization_method == "FP16"
        assert result.bit_width == 16
    
    def test_benchmark_result_to_dict(self):
        """Test that BenchmarkResult to_dict method works"""
        result = BenchmarkResult(
            model_id="test-model",
            quantization_method="FP16",
            bit_width=16,
            dataset="wikitext",
            perplexity=10.5,
            latency_ms=45.2,
            throughput_tokens_per_sec=100.0,
            vram_usage_mb=16000.0,
            model_size_mb=15000.0,
            timestamp="2024-01-01T00:00:00"
        )
        result_dict = result.to_dict()
        assert isinstance(result_dict, dict)
        assert result_dict["model_id"] == "test-model"
        assert result_dict["perplexity"] == 10.5
    
    def test_get_model_size(self):
        """Test model size calculation"""
        engine = BenchmarkEngine()
        model = Mock()
        param = Mock()
        param.numel = Mock(return_value=1000)  # numel is a method
        param.element_size = Mock(return_value=4)  # element_size is a method
        model.parameters.return_value = [param]
        
        size = engine._get_model_size(model)
        assert size == 4000 / 1024 / 1024  # 1000 * 4 / 1024 / 1024
