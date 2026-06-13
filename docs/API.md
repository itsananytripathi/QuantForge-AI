# QuantForge AI API Documentation

## Model Loader API

### `list_supported_models()`

List all supported models with their metadata.

**Returns:** `List[Dict[str, str]]`

Each dictionary contains:
- `model_id`: HuggingFace model identifier
- `name`: Model name
- `family`: Model family (llama, mistral, gemma)
- `params`: Parameter count (e.g., "8B")
- `context_length`: Maximum context length

**Example:**
```python
from src.model_loader import list_supported_models

models = list_supported_models()
for model in models:
    print(f"{model['name']}: {model['params']}")
```

---

### `load_model(model_id, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True, **kwargs)`

Load a model from HuggingFace.

**Parameters:**
- `model_id` (str): HuggingFace model identifier
- `device_map` (str): Device mapping strategy ("auto", "cpu", "cuda")
- `torch_dtype` (torch.dtype): PyTorch data type
- `trust_remote_code` (bool): Whether to trust remote code
- `**kwargs`: Additional arguments for AutoModelForCausalLM

**Returns:** `AutoModelForCausalLM`

**Example:**
```python
from src.model_loader import load_model
import torch

model = load_model(
    "meta-llama/Meta-Llama-3-8B",
    device_map="auto",
    torch_dtype=torch.float16
)
```

---

### `load_tokenizer(model_id, trust_remote_code=True, **kwargs)`

Load a tokenizer from HuggingFace.

**Parameters:**
- `model_id` (str): HuggingFace model identifier
- `trust_remote_code` (bool): Whether to trust remote code
- `**kwargs`: Additional arguments for AutoTokenizer

**Returns:** `AutoTokenizer`

**Example:**
```python
from src.model_loader import load_tokenizer

tokenizer = load_tokenizer("meta-llama/Meta-Llama-3-8B")
```

---

### `load_model_and_tokenizer(model_id, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True, **kwargs)`

Load both model and tokenizer.

**Parameters:** Same as individual load functions

**Returns:** `Tuple[AutoModelForCausalLM, AutoTokenizer]`

**Example:**
```python
from src.model_loader import load_model_and_tokenizer

model, tokenizer = load_model_and_tokenizer("meta-llama/Meta-Llama-3-8B")
```

---

## Benchmark Engine API

### `BenchmarkEngine`

Main benchmarking engine class.

**Initialization:**
```python
from src.benchmark import BenchmarkEngine

engine = BenchmarkEngine(results_dir="./results")
```

---

### `run_benchmark(model, tokenizer, model_id, quantization_method, bit_width, dataset="wikitext2", num_samples=128, sequence_length=2048)`

Run a benchmark on a quantized model.

**Parameters:**
- `model`: The quantized model
- `tokenizer`: The model's tokenizer
- `model_id` (str): HuggingFace model identifier
- `quantization_method` (str): Name of quantization method
- `bit_width` (int): Bit width used for quantization
- `dataset` (str): Dataset name for evaluation
- `num_samples` (int): Number of samples to evaluate
- `sequence_length` (int): Sequence length for evaluation

**Returns:** `BenchmarkResult`

**Example:**
```python
result = engine.run_benchmark(
    model=model,
    tokenizer=tokenizer,
    model_id="meta-llama/Meta-Llama-3-8B",
    quantization_method="GPTQ",
    bit_width=4,
    dataset="wikitext2"
)

print(f"Perplexity: {result.perplexity}")
print(f"Latency: {result.latency_ms} ms")
```

---

### `load_results()`

Load all benchmark results from the results directory.

**Returns:** `List[BenchmarkResult]`

**Example:**
```python
results = engine.load_results()
for result in results:
    print(f"{result.quantization_method}: {result.perplexity}")
```

---

## Comparison Engine API

### `ComparisonEngine`

Main comparison engine class.

**Initialization:**
```python
from src.comparison import ComparisonEngine

engine = ComparisonEngine(results_dir="./results")
```

---

### `compare_methods(metrics_list)`

Compare multiple quantization methods.

**Parameters:**
- `metrics_list` (List[ComparisonMetrics]): List of metrics for different methods

**Returns:** `Dict[str, Any]` - Comparison results with analysis

**Example:**
```python
from src.comparison import ComparisonMetrics

metrics = [
    ComparisonMetrics(
        model_id="meta-llama/Meta-Llama-3-8B",
        quantization_method="GPTQ",
        bit_width=4,
        model_size_mb=8000,
        vram_usage_mb=6000,
        inference_speed_tokens_per_sec=50,
        latency_ms=40,
        perplexity=12.5
    ),
    ComparisonMetrics(
        model_id="meta-llama/Meta-Llama-3-8B",
        quantization_method="AWQ",
        bit_width=4,
        model_size_mb=8000,
        vram_usage_mb=5800,
        inference_speed_tokens_per_sec=55,
        latency_ms=36,
        perplexity=11.8
    )
]

comparison = engine.compare_methods(metrics)
print(comparison['analysis'])
```

---

### `create_comparison_table(comparison)`

Create a formatted table from comparison results.

**Parameters:**
- `comparison` (Dict): Comparison result dictionary

**Returns:** `str` - Formatted table string

**Example:**
```python
table = engine.create_comparison_table(comparison)
print(table)
```

---

## Visualization API

### `Visualizer`

Creates visualizations for benchmark results.

**Initialization:**
```python
from src.visualization import Visualizer

viz = Visualizer()
```

---

### `create_benchmark_comparison_chart(data, metric="perplexity")`

Create a bar chart comparing benchmark results.

**Parameters:**
- `data` (List[Dict]): List of benchmark result dictionaries
- `metric` (str): Metric to visualize

**Returns:** `plotly.graph_objects.Figure`

**Example:**
```python
fig = viz.create_benchmark_comparison_chart(
    data=results,
    metric="perplexity"
)
fig.show()
```

---

### `create_latency_analysis_chart(data)`

Create a line chart for latency analysis.

**Parameters:**
- `data` (List[Dict]): List of benchmark result dictionaries

**Returns:** `plotly.graph_objects.Figure`

---

### `create_vram_analysis_chart(data)`

Create a stacked bar chart for VRAM analysis.

**Parameters:**
- `data` (List[Dict]): List of benchmark result dictionaries

**Returns:** `plotly.graph_objects.Figure`

---

### `create_multi_metric_dashboard(data)`

Create a dashboard with multiple metrics.

**Parameters:**
- `data` (List[Dict]): List of benchmark result dictionaries

**Returns:** `plotly.graph_objects.Figure` with subplots

---

## ALAQ Quantization API

### `ALAQQuantizer`

Adaptive Layer-Aware Quantization implementation.

**Initialization:**
```python
from src.quantforge_quant import ALAQQuantizer

quantizer = ALAQQuantizer(
    important_threshold=0.7,
    medium_threshold=0.4,
    calibration_samples=128
)
```

---

### `analyze_layer_importance(model, calibration_data)`

Analyze importance of each layer through sensitivity analysis.

**Parameters:**
- `model`: The model to analyze
- `calibration_data` (torch.Tensor): Calibration data

**Returns:** `Dict[str, float]` - Layer importance scores

---

### `assign_bit_widths(layer_importance)`

Assign bit-widths to layers based on importance.

**Parameters:**
- `layer_importance` (Dict): Dictionary of layer importance scores

**Returns:** `Dict[str, int]` - Layer bit-width assignments

---

### `quantize_model(model, calibration_data)`

Apply ALAQ quantization to the entire model.

**Parameters:**
- `model`: The model to quantize
- `calibration_data` (torch.Tensor): Calibration data

**Returns:** `Tuple[model, Dict]` - Quantized model and parameters

**Example:**
```python
from src.quantforge_quant import apply_alaq

quantized_model, summary = apply_alaq(
    model=model,
    calibration_data=calibration_data,
    important_threshold=0.7,
    medium_threshold=0.4
)

print(summary)
```

---

## Data Structures

### BenchmarkResult

```python
@dataclass
class BenchmarkResult:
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
```

### ComparisonMetrics

```python
@dataclass
class ComparisonMetrics:
    model_id: str
    quantization_method: str
    bit_width: int
    model_size_mb: float
    vram_usage_mb: float
    inference_speed_tokens_per_sec: float
    latency_ms: float
    accuracy: Optional[float] = None
    perplexity: Optional[float] = None
```
