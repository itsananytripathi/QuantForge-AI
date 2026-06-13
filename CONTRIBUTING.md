# Contributing to QuantForge AI

Thank you for your interest in contributing to QuantForge AI!

## How to Contribute

### Reporting Bugs

Before creating bug reports, please check the existing issues to avoid duplicates. When creating a bug report, include:

- A clear description of the problem
- Steps to reproduce the issue
- Expected behavior
- Actual behavior
- Environment details (OS, Python version, GPU if applicable)
- Relevant error messages or logs

### Suggesting Enhancements

Enhancement suggestions are welcome! Please provide:

- A clear description of the proposed enhancement
- Use cases for the enhancement
- Any alternative solutions you've considered
- Potential implementation approach (if technical)

### Pull Requests

1. Fork the repository
2. Create a branch for your feature (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Code Style

- Follow PEP 8 guidelines
- Use descriptive variable and function names
- Add docstrings to all functions and classes
- Keep functions focused and modular
- Add type hints where appropriate

### Adding New Quantization Methods

To add a new quantization method:

1. Create a new file in `src/` (e.g., `src/new_method.py`)
2. Implement the quantization logic
3. Add the method name to `SUPPORTED_METHODS` in `src/comparison.py`
4. Update the UI in `app.py` to include the new method
5. Add tests if applicable
6. Update documentation

### Adding New Models

To add support for a new model:

1. Add model metadata to `SUPPORTED_MODELS` in `src/model_loader.py`
2. Test loading and basic inference
3. Run benchmarks to ensure compatibility
4. Update documentation

### Adding New Visualizations

To add a new visualization type:

1. Add a new method to the `Visualizer` class in `src/visualization.py`
2. Follow the existing pattern for creating Plotly figures
3. Update the UI in `app.py` to use the new visualization
4. Add documentation

## Development Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/QuantForge-AI.git
cd QuantForge-AI

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .

# Run the dashboard
streamlit run app.py
```

## Testing

Before submitting a PR, ensure:

- Code follows the project style guidelines
- All existing tests pass
- New features include tests
- Documentation is updated
- The dashboard runs without errors

## Documentation

When adding features, please update:

- README.md (if user-facing)
- docs/API.md (if adding API endpoints)
- docs/ARCHITECTURE.md (if changing architecture)
- Inline code comments and docstrings

