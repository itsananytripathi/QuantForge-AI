"""
Comparison Engine Module - Compare Quantization Methods
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class ComparisonMetrics:
    """Metrics for comparing quantization methods."""
    model_id: str
    quantization_method: str
    bit_width: int
    model_size_mb: float
    vram_usage_mb: float
    inference_speed_tokens_per_sec: float
    latency_ms: float
    accuracy: Optional[float] = None
    perplexity: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ComparisonEngine:
    """Engine for comparing different quantization methods."""
    
    SUPPORTED_METHODS = ["GPTQ", "AWQ", "QLoRA", "ALAQ"]
    
    def __init__(self, results_dir: str = "./results"):
        """
        Initialize the comparison engine.
        
        Args:
            results_dir: Directory to store comparison results
        """
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
    def compare_methods(
        self,
        metrics_list: List[ComparisonMetrics]
    ) -> Dict[str, Any]:
        """
        Compare multiple quantization methods.
        
        Args:
            metrics_list: List of metrics for different quantization methods
            
        Returns:
            Dictionary containing comparison results
        """
        if len(metrics_list) < 2:
            raise ValueError("At least 2 methods are required for comparison")
        
        comparison = {
            "model_id": metrics_list[0].model_id,
            "timestamp": datetime.now().isoformat(),
            "methods": []
        }
        
        # Add each method's metrics
        for metrics in metrics_list:
            comparison["methods"].append({
                "method": metrics.quantization_method,
                "bit_width": metrics.bit_width,
                "model_size_mb": metrics.model_size_mb,
                "vram_usage_mb": metrics.vram_usage_mb,
                "inference_speed": metrics.inference_speed_tokens_per_sec,
                "latency_ms": metrics.latency_ms,
                "accuracy": metrics.accuracy,
                "perplexity": metrics.perplexity
            })
        
        # Calculate relative improvements
        comparison["analysis"] = self._analyze_comparison(metrics_list)
        
        # Save comparison
        self._save_comparison(comparison)
        
        return comparison
    
    def _analyze_comparison(self, metrics_list: List[ComparisonMetrics]) -> Dict[str, Any]:
        """
        Analyze the comparison results.
        
        Args:
            metrics_list: List of metrics to analyze
            
        Returns:
            Dictionary containing analysis results
        """
        analysis = {
            "best_vram_usage": None,
            "best_speed": None,
            "best_accuracy": None,
            "best_perplexity": None,
            "size_reduction": {}
        }
        
        # Find best in each category
        best_vram = min(metrics_list, key=lambda x: x.vram_usage_mb)
        analysis["best_vram_usage"] = {
            "method": best_vram.quantization_method,
            "value": best_vram.vram_usage_mb
        }
        
        best_speed = max(metrics_list, key=lambda x: x.inference_speed_tokens_per_sec)
        analysis["best_speed"] = {
            "method": best_speed.quantization_method,
            "value": best_speed.inference_speed_tokens_per_sec
        }
        
        if all(m.accuracy is not None for m in metrics_list):
            best_acc = max(metrics_list, key=lambda x: x.accuracy)
            analysis["best_accuracy"] = {
                "method": best_acc.quantization_method,
                "value": best_acc.accuracy
            }
        
        if all(m.perplexity is not None for m in metrics_list):
            best_ppl = min(metrics_list, key=lambda x: x.perplexity)
            analysis["best_perplexity"] = {
                "method": best_ppl.quantization_method,
                "value": best_ppl.perplexity
            }
        
        # Calculate size reduction relative to highest bit-width
        max_bit = max(m.bit_width for m in metrics_list)
        for metrics in metrics_list:
            if metrics.bit_width < max_bit:
                reduction = (1 - metrics.bit_width / max_bit) * 100
                analysis["size_reduction"][metrics.quantization_method] = reduction
        
        return analysis
    
    def _save_comparison(self, comparison: Dict[str, Any]):
        """Save comparison result to JSON file."""
        comparisons_file = self.results_dir / "comparisons.jsonl"
        
        with open(comparisons_file, "a") as f:
            f.write(json.dumps(comparison) + "\n")
    
    def load_comparisons(self) -> List[Dict[str, Any]]:
        """Load all comparison results."""
        comparisons_file = self.results_dir / "comparisons.jsonl"
        
        if not comparisons_file.exists():
            return []
        
        comparisons = []
        with open(comparisons_file, "r") as f:
            for line in f:
                comparisons.append(json.loads(line.strip()))
        
        return comparisons
    
    def create_comparison_table(
        self,
        comparison: Dict[str, Any]
    ) -> str:
        """
        Create a formatted table from comparison results.
        
        Args:
            comparison: Comparison result dictionary
            
        Returns:
            Formatted string table
        """
        table = f"\nComparison for {comparison['model_id']}\n"
        table += "=" * 80 + "\n"
        table += f"{'Method':<15} {'Bits':<8} {'VRAM (MB)':<12} {'Speed (tok/s)':<15} {'Latency (ms)':<15}\n"
        table += "-" * 80 + "\n"
        
        for method in comparison["methods"]:
            table += f"{method['method']:<15} {method['bit_width']:<8} "
            table += f"{method['vram_usage_mb']:<12.2f} {method['inference_speed']:<15.2f} "
            table += f"{method['latency_ms']:<15.2f}\n"
        
        table += "=" * 80 + "\n"
        
        # Add analysis
        if "analysis" in comparison:
            analysis = comparison["analysis"]
            table += "\nAnalysis:\n"
            if analysis.get("best_vram_usage"):
                table += f"  Best VRAM Usage: {analysis['best_vram_usage']['method']} "
                table += f"({analysis['best_vram_usage']['value']:.2f} MB)\n"
            if analysis.get("best_speed"):
                table += f"  Best Speed: {analysis['best_speed']['method']} "
                table += f"({analysis['best_speed']['value']:.2f} tok/s)\n"
            if analysis.get("best_accuracy"):
                table += f"  Best Accuracy: {analysis['best_accuracy']['method']} "
                table += f"({analysis['best_accuracy']['value']:.4f})\n"
            if analysis.get("best_perplexity"):
                table += f"  Best Perplexity: {analysis['best_perplexity']['method']} "
                table += f"({analysis['best_perplexity']['value']:.4f})\n"
        
        return table
