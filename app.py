"""
QuantForge AI - Streamlit Dashboard
"""

import streamlit as st
import torch
import pandas as pd
import json
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from model_loader import list_supported_models, load_model, load_tokenizer
from benchmark import BenchmarkEngine
from comparison import ComparisonEngine, ComparisonMetrics
from visualization import Visualizer
from quantforge_quant import apply_alaq


# Page configuration
st.set_page_config(
    page_title="QuantForge AI",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'tokenizer' not in st.session_state:
    st.session_state.tokenizer = None
if 'selected_model' not in st.session_state:
    st.session_state.selected_model = None
if 'benchmark_results' not in st.session_state:
    st.session_state.benchmark_results = []
if 'quantized_model' not in st.session_state:
    st.session_state.quantized_model = None
if 'quantization_method' not in st.session_state:
    st.session_state.quantization_method = None


# Sidebar
st.sidebar.title("QuantForge AI")
st.sidebar.markdown("---")

# Main navigation
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Dashboard", "Model Loader", "Quantization", "Benchmark", "Comparison", "Reports"
])


# Tab 1: Dashboard
with tab1:
    st.markdown('<h1 class="main-header">🔧 QuantForge AI Dashboard</h1>', unsafe_allow_html=True)
    st.markdown("Interactive platform for benchmarking, comparing, and analyzing LLM quantization techniques")
    
    st.markdown("---")
    
    # Display current model status
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Selected Model", st.session_state.selected_model if st.session_state.selected_model else "None")
    
    with col2:
        model_status = "Loaded" if st.session_state.model is not None else "Not Loaded"
        st.metric("Model Status", model_status)
    
    with col3:
        quant_status = st.session_state.quantization_method if st.session_state.quantization_method else "None"
        st.metric("Quantization", quant_status)
    
    with col4:
        result_count = len(st.session_state.benchmark_results)
        st.metric("Benchmark Results", result_count)
    
    st.markdown("---")
    
    # Quick stats
    if st.session_state.benchmark_results:
        st.subheader("Recent Benchmark Results")
        
        df = pd.DataFrame(st.session_state.benchmark_results)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if 'perplexity' in df.columns:
                avg_ppl = df['perplexity'].mean()
                st.metric("Avg Perplexity", f"{avg_ppl:.2f}")
        
        with col2:
            if 'latency_ms' in df.columns:
                avg_latency = df['latency_ms'].mean()
                st.metric("Avg Latency", f"{avg_latency:.2f} ms")
        
        with col3:
            if 'throughput_tokens_per_sec' in df.columns:
                avg_throughput = df['throughput_tokens_per_sec'].mean()
                st.metric("Avg Throughput", f"{avg_throughput:.2f} tok/s")
        
        with col4:
            if 'vram_usage_mb' in df.columns:
                avg_vram = df['vram_usage_mb'].mean()
                st.metric("Avg Memory", f"{avg_vram:.2f} MB")
        
        st.markdown("---")
        
        # Display most recent result details
        if len(df) > 0:
            latest = df.iloc[-1]
            st.subheader("Latest Benchmark Result")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Method", latest['quantization_method'])
                st.metric("Dataset", latest['dataset'])
            with col2:
                st.metric("Bit Width", f"{latest['bit_width']}-bit")
                st.metric("Perplexity", f"{latest['perplexity']:.2f}")
            with col3:
                st.metric("Latency", f"{latest['latency_ms']:.2f} ms")
                st.metric("Throughput", f"{latest['throughput_tokens_per_sec']:.2f} tok/s")
        
        st.markdown("---")
        st.dataframe(df.tail(10), use_container_width=True)
    else:
        st.info("No benchmark results yet. Load a model and run benchmarks to see results here.")


# Tab 2: Model Loader
with tab2:
    st.header("📥 Model Loader")
    
    st.markdown("Load models from HuggingFace for quantization and benchmarking.")
    
    # List available models
    models = list_supported_models()
    
    st.subheader("Available Models")
    
    model_options = [f"{m['name']} ({m['params']})" for m in models]
    selected_idx = st.selectbox(
        "Select a model to load",
        range(len(models)),
        format_func=lambda x: model_options[x]
    )
    
    selected_model_info = models[selected_idx]
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Model", selected_model_info['name'])
    with col2:
        st.metric("Parameters", selected_model_info['params'])
    with col3:
        st.metric("Context Length", selected_model_info['context_length'])
    
    st.markdown("---")
    
    # Load options
    col1, col2 = st.columns(2)
    
    with col1:
        device_map = st.selectbox("Device Map", ["auto", "cpu", "cuda"])
    
    with col2:
        precision = st.selectbox("Precision", ["float16", "float32", "bfloat16"])
    
    dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16
    }
    
    if st.button("Load Model", type="primary"):
        with st.spinner(f"Loading {selected_model_info['name']}..."):
            try:
                model_id = selected_model_info['model_id']
                model = load_model(model_id, device_map=device_map, torch_dtype=dtype_map[precision])
                tokenizer = load_tokenizer(model_id)
                
                st.session_state.model = model
                st.session_state.tokenizer = tokenizer
                st.session_state.selected_model = selected_model_info['name']
                
                st.success(f"Successfully loaded {selected_model_info['name']}!")
            except Exception as e:
                st.error(f"Error loading model: {str(e)}")


# Tab 3: Quantization
with tab3:
    st.header("⚡ Quantization")
    
    if st.session_state.model is None:
        st.warning("Please load a model first in the Model Loader tab.")
    else:
        st.markdown("Apply quantization methods to the loaded model.")
        
        quant_method = st.selectbox(
            "Quantization Method",
            ["GPTQ", "AWQ", "QLoRA", "ALAQ (Custom)"]
        )
        
        bit_width = st.select_slider(
            "Bit Width",
            options=[2, 3, 4, 5, 6, 7, 8],
            value=4
        )
        
        st.markdown("---")
        
        if quant_method == "ALAQ (Custom)":
            st.subheader("Adaptive Layer-Aware Quantization (ALAQ)")
            st.markdown("""
            ALAQ dynamically assigns bit-widths based on layer importance:
            - **Important layers** → 8-bit quantization
            - **Medium layers** → 6-bit quantization
            - **Less important layers** → 4-bit quantization
            """)
            
            col1, col2 = st.columns(2)
            with col1:
                important_threshold = st.slider("Important Layer Threshold", 0.0, 1.0, 0.7)
            with col2:
                medium_threshold = st.slider("Medium Layer Threshold", 0.0, 1.0, 0.4)
        
        if st.button("Apply Quantization", type="primary"):
            with st.spinner(f"Applying {quant_method} quantization..."):
                try:
                    if quant_method == "ALAQ (Custom)":
                        # Generate calibration data
                        device = next(st.session_state.model.parameters()).device
                        calibration_data = torch.randint(
                            0, st.session_state.tokenizer.vocab_size,
                            (32, 512),
                            device=device
                        )
                        
                        # Apply ALAQ quantization
                        quantized_model, summary = apply_alaq(
                            st.session_state.model,
                            calibration_data,
                            important_threshold=important_threshold,
                            medium_threshold=medium_threshold
                        )
                        
                        st.session_state.quantized_model = quantized_model
                        st.session_state.quantization_method = f"ALAQ-{bit_width}bit"
                        
                        st.success(f"ALAQ quantization applied successfully!")
                        st.json(summary)
                    else:
                        # For other methods, we'd integrate with legacy code
                        st.info(f"{quant_method} quantization would integrate with legacy GPTQ/AWQ/QLoRA implementations.")
                        st.session_state.quantization_method = f"{quant_method}-{bit_width}bit"
                        
                except Exception as e:
                    st.error(f"Error during quantization: {str(e)}")


# Tab 4: Benchmark
with tab4:
    st.header("📊 Benchmark")
    
    if st.session_state.model is None:
        st.warning("Please load a model first in the Model Loader tab.")
    else:
        st.markdown("Run benchmarks on the quantized model.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            dataset = st.selectbox(
                "Dataset",
                ["wikitext", "piqa", "hellaswag", "arc_easy"]
            )
        
        with col2:
            num_samples = st.slider("Number of Samples", 32, 512, 128)
        
        sequence_length = st.slider("Sequence Length", 512, 4096, 2048)
        
        st.markdown("---")
        
        if st.button("Run Benchmark", type="primary"):
            with st.spinner("Running benchmark..."):
                try:
                    benchmark_engine = BenchmarkEngine()
                    
                    # Use quantized model if available, otherwise use original model
                    model_to_benchmark = st.session_state.quantized_model if st.session_state.quantized_model is not None else st.session_state.model
                    quant_method = st.session_state.quantization_method if st.session_state.quantization_method else "FP16"
                    bit_width = 16 if quant_method == "FP16" else int(quant_method.split("-")[1].replace("bit", ""))
                    
                    # Run actual benchmark
                    result = benchmark_engine.run_benchmark(
                        model=model_to_benchmark,
                        tokenizer=st.session_state.tokenizer,
                        model_id=st.session_state.selected_model,
                        quantization_method=quant_method,
                        bit_width=bit_width,
                        dataset=dataset,
                        num_samples=num_samples,
                        sequence_length=sequence_length
                    )
                    
                    # Convert to dict for session state
                    result_dict = result.to_dict()
                    st.session_state.benchmark_results.append(result_dict)
                    
                    st.success("Benchmark completed!")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Perplexity", f"{result.perplexity:.2f}")
                    with col2:
                        st.metric("Latency", f"{result.latency_ms:.2f} ms")
                    with col3:
                        st.metric("Throughput", f"{result.throughput_tokens_per_sec:.2f} tok/s")
                    with col4:
                        st.metric("Memory", f"{result.vram_usage_mb:.2f} MB")
                    
                except Exception as e:
                    st.error(f"Error running benchmark: {str(e)}")


# Tab 5: Comparison
with tab5:
    st.header("🔍 Comparison")
    
    st.markdown("Compare different quantization methods side-by-side.")
    
    if len(st.session_state.benchmark_results) < 2:
        st.info("Run at least 2 benchmarks with different quantization methods to compare them.")
    else:
        df = pd.DataFrame(st.session_state.benchmark_results)
        
        # Method selection
        methods = df['quantization_method'].unique()
        selected_methods = st.multiselect(
            "Select methods to compare",
            methods,
            default=list(methods)
        )
        
        if selected_methods:
            comparison_df = df[df['quantization_method'].isin(selected_methods)]
            
            st.subheader("Comparison Table")
            st.dataframe(comparison_df, use_container_width=True)
            
            # Visualizations
            visualizer = Visualizer()
            
            st.markdown("---")
            st.subheader("Visualizations")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if 'perplexity' in comparison_df.columns:
                    fig = visualizer.create_benchmark_comparison_chart(
                        comparison_df.to_dict('records'),
                        metric='perplexity'
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                if 'latency_ms' in comparison_df.columns:
                    fig = visualizer.create_latency_analysis_chart(
                        comparison_df.to_dict('records')
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                if 'vram_usage_mb' in comparison_df.columns:
                    fig = visualizer.create_vram_analysis_chart(
                        comparison_df.to_dict('records')
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                if 'throughput_tokens_per_sec' in comparison_df.columns:
                    fig = visualizer.create_benchmark_comparison_chart(
                        comparison_df.to_dict('records'),
                        metric='throughput_tokens_per_sec'
                    )
                    st.plotly_chart(fig, use_container_width=True)


# Tab 6: Reports
with tab6:
    st.header("📑 Reports")
    
    st.markdown("View and export benchmark results.")
    
    if not st.session_state.benchmark_results:
        st.info("No benchmark results available.")
    else:
        df = pd.DataFrame(st.session_state.benchmark_results)
        
        st.subheader("All Results")
        st.dataframe(df, use_container_width=True)
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Export Results")
            export_format = st.selectbox("Format", ["JSON", "CSV"])
            
            if st.button("Download"):
                if export_format == "JSON":
                    json_data = json.dumps(st.session_state.benchmark_results, indent=2)
                    st.download_button(
                        "Download JSON",
                        json_data,
                        "benchmark_results.json",
                        "application/json"
                    )
                else:
                    csv_data = df.to_csv(index=False)
                    st.download_button(
                        "Download CSV",
                        csv_data,
                        "benchmark_results.csv",
                        "text/csv"
                    )
        
        with col2:
            st.subheader("Statistics")
            st.write(df.describe())
        
        st.markdown("---")
        
        # Multi-metric dashboard
        visualizer = Visualizer()
        fig = visualizer.create_multi_metric_dashboard(df.to_dict('records'))
        st.plotly_chart(fig, use_container_width=True)


# Footer
st.markdown("---")
st.markdown("""
**QuantForge AI** - Interactive platform for benchmarking, comparing, and analyzing LLM quantization techniques.

Author: Anany Tripathi
""")
