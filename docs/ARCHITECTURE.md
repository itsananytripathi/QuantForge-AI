# QuantForge AI Architecture

## Overview

QuantForge AI is designed as a modular platform for benchmarking and comparing LLM quantization methods. The architecture follows a clean separation of concerns with dedicated modules for each major functionality.

## Core Components

### 1. Model Loader (`src/model_loader.py`)

Handles integration with HuggingFace models.

**Key Functions:**
- `list_supported_models()` - Returns available models with metadata
- `load_model()` - Loads models from HuggingFace
- `load_tokenizer()` - Loads tokenizers
- `load_model_and_tokenizer()` - Convenience function for loading both

**Supported Models:**
- Meta-Llama-3-8B
- Mistral-7B
- Gemma-7B

### 2. Benchmark Engine (`src/benchmark.py`)

Runs benchmarks on quantized models and collects metrics.

**Key Classes:**
- `BenchmarkResult` - Data class for storing benchmark results
- `BenchmarkEngine` - Main benchmarking engine

**Metrics Collected:**
- Perplexity (PPL)
- Inference latency (ms)
- Throughput (tokens/sec)
- VRAM usage (MB)
- Model size (MB)

### 3. Comparison Engine (`src/comparison.py`)

Compares multiple quantization methods and provides analysis.

**Key Classes:**
- `ComparisonMetrics` - Data class for comparison metrics
- `ComparisonEngine` - Main comparison engine

**Supported Methods:**
- GPTQ
- AWQ
- QLoRA
- ALAQ (Custom)

### 4. Visualization (`src/visualization.py`)

Creates interactive charts using Plotly.

**Key Class:**
- `Visualizer` - Creates various chart types

**Chart Types:**
- Benchmark comparison bar charts
- Latency analysis line charts
- VRAM usage analysis
- Accuracy comparison radar charts
- Multi-metric dashboards
- Heatmaps
- Scatter plots

### 5. Custom Quantization (`src/quantforge_quant.py`)

Implements Adaptive Layer-Aware Quantization (ALAQ).

**Key Classes:**
- `ALAQQuantizer` - Main ALAQ implementation

**ALAQ Algorithm:**
1. Analyze layer importance through sensitivity analysis
2. Assign bit-widths based on importance:
   - Important layers → 8-bit
   - Medium layers → 6-bit
   - Less important layers → 4-bit
3. Quantize each layer with assigned bit-width

### 6. Streamlit Dashboard (`app.py`)

Interactive web interface with 6 tabs:
- Dashboard - Overview and quick stats
- Model Loader - Load models from HuggingFace
- Quantization - Apply quantization methods
- Benchmark - Run benchmarks
- Comparison - Compare methods side-by-side
- Reports - View and export results

## Data Flow

```
User (Streamlit UI)
    ↓
Model Loader → Load Model
    ↓
Quantization Module → Apply Quantization
    ↓
Benchmark Engine → Run Benchmarks
    ↓
Comparison Engine → Compare Results
    ↓
Visualization → Create Charts
    ↓
Reports → Export Data
```

## Directory Structure

```
QuantForge-AI/
├── app.py                      # Streamlit dashboard
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── src/                        # Source code
│   ├── __init__.py
│   ├── model_loader.py         # HuggingFace integration
│   ├── benchmark.py            # Benchmark engine
│   ├── comparison.py           # Comparison engine
│   ├── visualization.py        # Plotly charts
│   └── quantforge_quant.py     # ALAQ quantization
├── results/                    # Benchmark results (JSONL)
├── assets/                     # Static assets
├── docs/                       # Documentation
│   ├── ARCHITECTURE.md
│   └── API.md
├── legacy/                     # Original research code (preserved)
│   ├── gptq.py
│   ├── main.py
│   ├── llama.py
│   └── ...
└── images/                     # Images and screenshots
```

## Extension Points

### Adding New Quantization Methods

1. Implement the method in a new file in `src/`
2. Add to `SUPPORTED_METHODS` in `comparison.py`
3. Update the UI in `app.py` to include the new method
4. Add visualization support if needed

### Adding New Models

1. Add model metadata to `SUPPORTED_MODELS` in `model_loader.py`
2. Test loading and benchmarking
3. Update documentation

### Adding New Metrics

1. Add metric to `BenchmarkResult` dataclass
2. Implement measurement logic in `BenchmarkEngine`
3. Add visualization support in `Visualizer`
4. Update comparison analysis in `ComparisonEngine`

## Performance Considerations

- Models are loaded with device_map="auto" for optimal GPU utilization
- Benchmark results are streamed to disk (JSONL format) to handle large datasets
- Visualization uses Plotly for interactive, performant charts
- Calibration data is cached to speed up repeated benchmarks

## Security Considerations

- All model loading uses `trust_remote_code=True` - review models before loading
- No user input is directly executed
- Results are stored locally only
