# Legacy Research Code

This directory contains the original research implementation from the LLaMA3-Quantization paper. These files are preserved for reference and can be integrated into the new QuantForge AI architecture if needed.

## Contents

- `gptq.py` - GPTQ quantization implementation
- `main.py` - Original main evaluation script
- `llama.py` - LLaMA model implementation
- `irqlora.py` - IR-QLoRA quantization method
- `categories.py` - Evaluation categories
- `datautils.py` - Data loading utilities
- `utils.py` - General utilities
- `parallel_utils.py` - Multi-GPU utilities
- `models/` - Model implementations
- `quant/` - Quantization modules
- `lm_eval/` - Language model evaluation framework
- `scripts/` - Evaluation scripts

## Integration

These legacy components can be integrated into the new QuantForge AI architecture by:

1. Wrapping the quantization methods in the new `src/` module structure
2. Adapting the evaluation code to work with the new benchmark engine
3. Integrating the model loaders with the new HuggingFace integration

## Note

The legacy code is provided as-is and may require updates to work with the latest dependencies. The new QuantForge AI architecture provides a cleaner, more modular approach to quantization benchmarking.
