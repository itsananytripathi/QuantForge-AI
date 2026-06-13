"""
Visualization Module - Plotly Charts
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from typing import Dict, List, Optional, Any
import numpy as np


class Visualizer:
    """Create visualizations for benchmark results."""
    
    def __init__(self):
        """Initialize the visualizer."""
        self.color_palette = px.colors.qualitative.Set2
    
    def create_benchmark_comparison_chart(
        self,
        data: List[Dict[str, Any]],
        metric: str = "perplexity"
    ) -> go.Figure:
        """
        Create a bar chart comparing benchmark results.
        
        Args:
            data: List of benchmark result dictionaries
            metric: Metric to visualize (perplexity, latency, vram_usage, etc.)
            
        Returns:
            Plotly figure
        """
        df = pd.DataFrame(data)
        
        fig = go.Figure()
        
        for method in df['quantization_method'].unique():
            method_data = df[df['quantization_method'] == method]
            fig.add_trace(go.Bar(
                name=method,
                x=method_data['bit_width'],
                y=method_data[metric],
                marker_color=self.color_palette[list(df['quantization_method'].unique()).index(method) % len(self.color_palette)]
            ))
        
        fig.update_layout(
            title=f'Benchmark Comparison - {metric.replace("_", " ").title()}',
            xaxis_title='Bit Width',
            yaxis_title=metric.replace("_", " ").title(),
            barmode='group',
            hovermode='x unified'
        )
        
        return fig
    
    def create_latency_analysis_chart(
        self,
        data: List[Dict[str, Any]]
    ) -> go.Figure:
        """
        Create a line chart for latency analysis.
        
        Args:
            data: List of benchmark result dictionaries
            
        Returns:
            Plotly figure
        """
        df = pd.DataFrame(data)
        
        fig = go.Figure()
        
        for method in df['quantization_method'].unique():
            method_data = df[df['quantization_method'] == method].sort_values('bit_width')
            fig.add_trace(go.Scatter(
                name=method,
                x=method_data['bit_width'],
                y=method_data['latency_ms'],
                mode='lines+markers',
                line=dict(width=2),
                marker=dict(size=8)
            ))
        
        fig.update_layout(
            title='Latency Analysis by Quantization Method',
            xaxis_title='Bit Width',
            yaxis_title='Latency (ms)',
            hovermode='x unified'
        )
        
        return fig
    
    def create_vram_analysis_chart(
        self,
        data: List[Dict[str, Any]]
    ) -> go.Figure:
        """
        Create a stacked bar chart for VRAM analysis.
        
        Args:
            data: List of benchmark result dictionaries
            
        Returns:
            Plotly figure
        """
        df = pd.DataFrame(data)
        
        fig = go.Figure()
        
        for method in df['quantization_method'].unique():
            method_data = df[df['quantization_method'] == method].sort_values('bit_width')
            fig.add_trace(go.Bar(
                name=method,
                x=method_data['bit_width'],
                y=method_data['vram_usage_mb'],
                marker_color=self.color_palette[list(df['quantization_method'].unique()).index(method) % len(self.color_palette)]
            ))
        
        fig.update_layout(
            title='VRAM Usage Analysis',
            xaxis_title='Bit Width',
            yaxis_title='VRAM Usage (MB)',
            barmode='group',
            hovermode='x unified'
        )
        
        return fig
    
    def create_accuracy_comparison_chart(
        self,
        data: List[Dict[str, Any]]
    ) -> go.Figure:
        """
        Create a radar chart for accuracy comparison.
        
        Args:
            data: List of benchmark result dictionaries
            
        Returns:
            Plotly figure
        """
        df = pd.DataFrame(data)
        
        # Filter data that has accuracy
        df = df[df['accuracy'].notna()]
        
        if df.empty:
            fig = go.Figure()
            fig.update_layout(title='No accuracy data available')
            return fig
        
        fig = go.Figure()
        
        for method in df['quantization_method'].unique():
            method_data = df[df['quantization_method'] == method]
            fig.add_trace(go.Scatterpolar(
                name=method,
                r=method_data['accuracy'],
                theta=method_data['bit_width'].astype(str),
                fill='toself'
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )
            ),
            title='Accuracy Comparison by Bit Width',
            showlegend=True
        )
        
        return fig
    
    def create_multi_metric_dashboard(
        self,
        data: List[Dict[str, Any]]
    ) -> go.Figure:
        """
        Create a dashboard with multiple metrics.
        
        Args:
            data: List of benchmark result dictionaries
            
        Returns:
            Plotly figure with subplots
        """
        df = pd.DataFrame(data)
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Perplexity', 'Latency (ms)', 'VRAM Usage (MB)', 'Throughput (tok/s)'),
            specs=[[{"type": "bar"}, {"type": "scatter"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        metrics = ['perplexity', 'latency_ms', 'vram_usage_mb', 'throughput_tokens_per_sec']
        positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
        chart_types = ['bar', 'scatter', 'bar', 'bar']
        
        for metric, pos, chart_type in zip(metrics, positions, chart_types):
            for method in df['quantization_method'].unique():
                method_data = df[df['quantization_method'] == method].sort_values('bit_width')
                
                if chart_type == 'bar':
                    fig.add_trace(
                        go.Bar(
                            name=method,
                            x=method_data['bit_width'],
                            y=method_data[metric],
                            showlegend=(pos == (1, 1))
                        ),
                        row=pos[0], col=pos[1]
                    )
                else:
                    fig.add_trace(
                        go.Scatter(
                            name=method,
                            x=method_data['bit_width'],
                            y=method_data[metric],
                            mode='lines+markers',
                            showlegend=(pos == (1, 1))
                        ),
                        row=pos[0], col=pos[1]
                    )
        
        fig.update_layout(
            title_text='QuantForge AI - Multi-Metric Dashboard',
            height=800,
            showlegend=True
        )
        
        return fig
    
    def create_method_comparison_heatmap(
        self,
        data: List[Dict[str, Any]]
    ) -> go.Figure:
        """
        Create a heatmap comparing methods across metrics.
        
        Args:
            data: List of benchmark result dictionaries
            
        Returns:
            Plotly figure
        """
        df = pd.DataFrame(data)
        
        # Pivot data for heatmap
        pivot_data = df.pivot_table(
            index='quantization_method',
            columns='bit_width',
            values='perplexity',
            aggfunc='mean'
        )
        
        fig = go.Figure(data=go.Heatmap(
            z=pivot_data.values,
            x=pivot_data.columns,
            y=pivot_data.index,
            colorscale='Viridis',
            colorbar=dict(title='Perplexity')
        ))
        
        fig.update_layout(
            title='Perplexity Heatmap by Method and Bit Width',
            xaxis_title='Bit Width',
            yaxis_title='Quantization Method'
        )
        
        return fig
    
    def create_size_vs_accuracy_scatter(
        self,
        data: List[Dict[str, Any]]
    ) -> go.Figure:
        """
        Create a scatter plot comparing model size vs accuracy.
        
        Args:
            data: List of benchmark result dictionaries
            
        Returns:
            Plotly figure
        """
        df = pd.DataFrame(data)
        
        # Filter data that has both accuracy and model size
        df = df[(df['accuracy'].notna()) & (df['model_size_mb'].notna())]
        
        if df.empty:
            fig = go.Figure()
            fig.update_layout(title='No accuracy/size data available')
            return fig
        
        fig = go.Figure()
        
        for method in df['quantization_method'].unique():
            method_data = df[df['quantization_method'] == method]
            fig.add_trace(go.Scatter(
                name=method,
                x=method_data['model_size_mb'],
                y=method_data['accuracy'],
                mode='markers',
                marker=dict(
                    size=10,
                    opacity=0.7
                ),
                text=method_data['bit_width'].astype(str) + ' bits',
                hovertemplate='<b>%{text}</b><br>' +
                            'Size: %{x:.2f} MB<br>' +
                            'Accuracy: %{y:.4f}<extra></extra>'
            ))
        
        fig.update_layout(
            title='Model Size vs Accuracy Trade-off',
            xaxis_title='Model Size (MB)',
            yaxis_title='Accuracy',
            hovermode='closest'
        )
        
        return fig
