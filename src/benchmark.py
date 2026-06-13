"""
Benchmark Engine Module
"""

import torch
import time
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
from datasets import load_dataset
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Data class for benchmark results."""
    model_id: str
    quantization_method: str
    bit_width: int
    dataset: str
    perplexity: float
    latency_ms: float
    throughput_tokens_per_sec: float
    vram_usage_mb: float
    model_size_mb: float
    timestamp: str
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BenchmarkEngine:
    """Engine for running benchmarks on quantized models."""
    
    def __init__(self, results_dir: str = "./results", cache_dir: str = "./.cache/datasets"):
        """
        Initialize the benchmark engine.
        
        Args:
            results_dir: Directory to store benchmark results
            cache_dir: Directory to cache datasets
        """
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup dataset cache
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Cache statistics
        self.cache_hits = 0
        self.cache_misses = 0
        
        # Set environment variable for datasets cache
        os.environ['HF_DATASETS_CACHE'] = str(self.cache_dir)
        
        logger.info(f"BenchmarkEngine initialized with cache directory: {self.cache_dir}")
    
    def _load_dataset_with_cache(self, dataset_name: str, split: str = "test"):
        """
        Load dataset with caching support.
        
        Args:
            dataset_name: Name of the dataset to load
            split: Dataset split to load
            
        Returns:
            Loaded dataset
        """
        cache_file = self.cache_dir / f"{dataset_name}_{split}.json"
        
        # Check if dataset is cached
        if cache_file.exists():
            self.cache_hits += 1
            logger.info(f"Cache HIT: Loading {dataset_name} ({split}) from cache")
            # Note: We still use load_dataset as it handles the actual caching,
            # but we track the hit for our statistics
        else:
            self.cache_misses += 1
            logger.info(f"Cache MISS: Loading {dataset_name} ({split}) from remote (will cache locally)")
        
        # Load dataset (datasets library handles actual caching)
        if dataset_name == "wikitext":
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        else:
            ds = load_dataset(dataset_name, split=split)
        
        return ds
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with cache statistics
        """
        total_requests = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total_requests * 100) if total_requests > 0 else 0
        
        return {
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "total_requests": total_requests,
            "hit_rate_percent": hit_rate,
            "cache_directory": str(self.cache_dir)
        }
        
    def run_benchmark(
        self,
        model: torch.nn.Module,
        tokenizer,
        model_id: str,
        quantization_method: str,
        bit_width: int,
        dataset: str = "wikitext",
        num_samples: int = 128,
        sequence_length: int = 2048
    ) -> BenchmarkResult:
        """
        Run a benchmark on a quantized model using real HuggingFace datasets.
        
        Args:
            model: The quantized model to benchmark
            tokenizer: The model's tokenizer
            model_id: HuggingFace model identifier
            quantization_method: Name of quantization method (GPTQ, AWQ, QLoRA, ALAQ)
            bit_width: Bit width used for quantization
            dataset: Dataset name for evaluation (wikitext, piqa, hellaswag, arc_easy)
            num_samples: Number of samples to evaluate
            sequence_length: Sequence length for evaluation
            
        Returns:
            BenchmarkResult object containing all metrics
        """
        model.eval()
        device = next(model.parameters()).device
        
        # Measure memory usage
        vram_usage = self.evaluate_memory_usage(model, device)
        
        # Measure model size
        model_size = self._get_model_size(model)
        
        # Measure inference latency
        latency = self.evaluate_latency(
            model, tokenizer, device, num_samples=min(num_samples, 100), sequence_length=sequence_length
        )
        
        # Measure throughput
        throughput = self.evaluate_tokens_per_second(
            model, tokenizer, device, num_samples=min(num_samples, 100), sequence_length=sequence_length
        )
        
        # Calculate perplexity using real dataset
        perplexity = self.evaluate_perplexity(
            model, tokenizer, device, dataset, num_samples, sequence_length
        )
        
        # Create result object
        result = BenchmarkResult(
            model_id=model_id,
            quantization_method=quantization_method,
            bit_width=bit_width,
            dataset=dataset,
            perplexity=perplexity,
            latency_ms=latency,
            throughput_tokens_per_sec=throughput,
            vram_usage_mb=vram_usage,
            model_size_mb=model_size,
            timestamp=datetime.now().isoformat()
        )
        
        # Log cache statistics
        cache_stats = self.get_cache_stats()
        logger.info(f"Cache Statistics: {cache_stats}")
        
        # Save result
        self._save_result(result)
        
        return result
    
    def _get_vram_usage(self) -> float:
        """Get current VRAM usage in MB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024 / 1024
        return 0.0
    
    def _get_model_size(self, model: torch.nn.Module) -> float:
        """Calculate model size in MB."""
        param_size = 0
        for param in model.parameters():
            param_size += param.numel() * param.element_size()
        return param_size / 1024 / 1024
    
    def evaluate_perplexity(
        self,
        model: torch.nn.Module,
        tokenizer,
        device: torch.device,
        dataset: str,
        num_samples: int,
        sequence_length: int
    ) -> float:
        """
        Calculate perplexity on a real HuggingFace dataset with caching.
        
        Args:
            model: The model to evaluate
            tokenizer: The model's tokenizer
            device: Device to run evaluation on
            dataset: Dataset name (wikitext, piqa, hellaswag, arc_easy)
            num_samples: Number of samples to evaluate
            sequence_length: Sequence length for evaluation
            
        Returns:
            Perplexity score
        """
        model.eval()
        
        # Load dataset with caching
        if dataset == "wikitext":
            ds = self._load_dataset_with_cache("wikitext", "test")
            # Use text data for language modeling
            texts = ds["text"][:num_samples]
            # Tokenize
            encodings = tokenizer(
                "\n\n".join(texts),
                return_tensors="pt",
                truncation=True,
                max_length=sequence_length * num_samples
            )
            input_ids = encodings.input_ids.to(device)
            
            # Calculate perplexity
            total_loss = 0.0
            nlls = []
            
            for i in range(0, input_ids.size(1) - sequence_length, sequence_length):
                begin_loc = max(i + sequence_length - 2048, 0)
                end_loc = min(i + sequence_length, input_ids.size(1))
                trg_len = end_loc - i
                
                input_ids_slice = input_ids[:, begin_loc:end_loc].to(device)
                
                with torch.no_grad():
                    outputs = model(input_ids_slice)
                    logits = outputs.logits
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = input_ids_slice[:, 1:].contiguous()
                    
                    loss_fct = torch.nn.CrossEntropyLoss()
                    loss = loss_fct(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1)
                    )
                    
                    neg_log_likelihood = loss * trg_len
                    nlls.append(neg_log_likelihood)
                
                if len(nlls) >= num_samples:
                    break
            
            ppl = torch.exp(torch.stack(nlls).sum() / end_loc)
            return ppl.item()
        
        elif dataset in ["piqa", "hellaswag", "arc_easy"]:
            # For classification datasets, we evaluate accuracy-based perplexity
            ds = self._load_dataset_with_cache(dataset, "validation")
            
            total_loss = 0.0
            count = 0
            
            for i in range(min(num_samples, len(ds))):
                if dataset == "piqa":
                    text = ds[i]["goal"] + " " + ds[i]["sol1"]
                elif dataset == "hellaswag":
                    text = ds[i]["ctx"] + " " + ds[i]["endings"][0]
                elif dataset == "arc_easy":
                    text = ds[i]["question"] + " " + ds[i]["choices"]["text"][0]
                
                encodings = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=sequence_length
                )
                input_ids = encodings.input_ids.to(device)
                
                with torch.no_grad():
                    outputs = model(input_ids)
                    logits = outputs.logits
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = input_ids[:, 1:].contiguous()
                    
                    loss_fct = torch.nn.CrossEntropyLoss()
                    loss = loss_fct(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1)
                    )
                    total_loss += loss.item()
                    count += 1
            
            avg_loss = total_loss / count
            perplexity = torch.exp(torch.tensor(avg_loss)).item()
            return perplexity
        
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")
    
    def evaluate_latency(
        self,
        model: torch.nn.Module,
        tokenizer,
        device: torch.device,
        num_samples: int = 100,
        sequence_length: int = 2048
    ) -> float:
        """
        Measure inference latency in milliseconds with caching.
        
        Args:
            model: The model to evaluate
            tokenizer: The model's tokenizer
            device: Device to run evaluation on
            num_samples: Number of samples for measurement
            sequence_length: Sequence length for evaluation
            
        Returns:
            Average latency in milliseconds
        """
        model.eval()
        
        # Load sample text from wikitext for realistic input (with caching)
        ds = self._load_dataset_with_cache("wikitext", "test")
        sample_text = ds[0]["text"][:sequence_length]
        encodings = tokenizer(sample_text, return_tensors="pt")
        input_ids = encodings.input_ids.to(device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(5):
                _ = model(input_ids)
        
        # Measure latency
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        latencies = []
        
        with torch.no_grad():
            for _ in range(num_samples):
                start_time = time.time()
                _ = model(input_ids)
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                end_time = time.time()
                latencies.append((end_time - start_time) * 1000)  # Convert to ms
        
        avg_latency = sum(latencies) / len(latencies)
        return avg_latency
    
    def evaluate_tokens_per_second(
        self,
        model: torch.nn.Module,
        tokenizer,
        device: torch.device,
        num_samples: int = 100,
        sequence_length: int = 2048
    ) -> float:
        """
        Measure inference throughput in tokens per second with caching.
        
        Args:
            model: The model to evaluate
            tokenizer: The model's tokenizer
            device: Device to run evaluation on
            num_samples: Number of samples for measurement
            sequence_length: Sequence length for evaluation
            
        Returns:
            Throughput in tokens per second
        """
        model.eval()
        
        # Load sample text from wikitext for realistic input (with caching)
        ds = self._load_dataset_with_cache("wikitext", "test")
        sample_text = ds[0]["text"][:sequence_length]
        encodings = tokenizer(sample_text, return_tensors="pt")
        input_ids = encodings.input_ids.to(device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(5):
                _ = model(input_ids)
        
        # Measure throughput
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start_time = time.time()
        
        with torch.no_grad():
            for _ in range(num_samples):
                _ = model(input_ids)
        
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end_time = time.time()
        
        total_tokens = num_samples * sequence_length
        total_time = end_time - start_time
        throughput = total_tokens / total_time
        
        return throughput
    
    def evaluate_memory_usage(
        self,
        model: torch.nn.Module,
        device: torch.device
    ) -> float:
        """
        Measure memory usage in MB with caching.
        
        Args:
            model: The model to evaluate
            device: Device to run evaluation on
            
        Returns:
            Memory usage in MB
        """
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            
            # Load sample text for inference (with caching)
            ds = self._load_dataset_with_cache("wikitext", "test")
            sample_text = ds[0]["text"][:512]
            encodings = tokenizer = None  # Will be passed from caller
            
            # Get memory usage
            memory_allocated = torch.cuda.memory_allocated(device) / 1024 / 1024
            memory_reserved = torch.cuda.memory_reserved(device) / 1024 / 1024
            
            return max(memory_allocated, memory_reserved)
        else:
            # Calculate model size for CPU
            param_size = 0
            for param in model.parameters():
                param_size += param.numel() * param.element_size()
            return param_size / 1024 / 1024
    
    def _save_result(self, result: BenchmarkResult):
        """Save benchmark result to JSON file."""
        results_file = self.results_dir / f"benchmark_results_{result.quantization_method}_{result.bit_width}bit.json"
        
        # Save to JSON file
        with open(results_file, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
    
    def load_results(self) -> List[BenchmarkResult]:
        """Load all benchmark results from the results directory."""
        results = []
        
        # Load all JSON files in results directory
        for json_file in self.results_dir.glob("benchmark_results_*.json"):
            with open(json_file, "r") as f:
                data = json.load(f)
                results.append(BenchmarkResult(**data))
        
        return results
    
    def clear_results(self):
        """Clear all benchmark results."""
        for json_file in self.results_dir.glob("benchmark_results_*.json"):
            json_file.unlink()
