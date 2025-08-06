#!/usr/bin/env python3
"""
Configuration file for the Dynamic Market Network Connectivity (dMNC) project
Project: Unsupervised Market Crash Precursor Detection Based on Dynamic Market Network Connectivity Graph
"""

import os
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.absolute()

# Directory structure
DIRS = {
    'data': PROJECT_ROOT / 'data',
    'outputs': PROJECT_ROOT / 'outputs',
    'figures': PROJECT_ROOT / 'figures',
    'models': PROJECT_ROOT / 'models',
    'src': PROJECT_ROOT / 'src',
    'notebooks': PROJECT_ROOT / 'notebooks',
    'reports': PROJECT_ROOT / 'reports'
}

# Data files
DATA_FILES = {
    'dmnc_data': DIRS['data'] / 'sliding_etf_dfnc_2005_2024_all.npz',
    'graph_embeddings': DIRS['outputs'] / 'graph_embeddings.npz',
    'baseline_results': DIRS['outputs'] / 'baseline_results.npz',
    'gcn_results': DIRS['outputs'] / 'gcn_results.npz',
    'dgi_results': DIRS['outputs'] / 'dgi_results.npz',
    'temporal_results': DIRS['outputs'] / 'temporal_results.npz'
}

# Model files
MODEL_FILES = {
    'gcn_model': DIRS['models'] / 'gcn_model.pth',
    'dgi_model': DIRS['models'] / 'dgi_model.pth',
    'lstm_model': DIRS['models'] / 'lstm_autoencoder.pth'
}

# Figure files
FIGURE_FILES = {
    'data_analysis': DIRS['figures'] / 'data_analysis.png',
    'baseline_analysis': DIRS['figures'] / 'baseline_clustering.png',
    'gcn_analysis': DIRS['figures'] / 'gcn_graph_learning.png',
    'dgi_analysis': DIRS['figures'] / 'dgi_representation_learning.png',
    'temporal_analysis': DIRS['figures'] / 'temporal_dynamics.png',
    'comprehensive_comparison': DIRS['figures'] / 'comprehensive_comparison.png'
}

# Report files
REPORT_FILES = {
    'final_report': DIRS['reports'] / 'final_research_report.md',
    'technical_appendix': DIRS['reports'] / 'technical_appendix.md'
}

# Model hyperparameters
HYPERPARAMS = {
    'baseline': {
        'pca_components': 20,
        'n_clusters_range': (2, 30),
        'random_state': 42
    },
    'gcn': {
        'hidden_dim': 64,
        'output_dim': 32,
        'num_layers': 3,
        'dropout': 0.1,
        'learning_rate': 0.001,
        'epochs': 200,
        'batch_size': 64
    },
    'dgi': {
        'hidden_dim': 512,
        'output_dim': 128,
        'dropout': 0.2,
        'learning_rate': 0.001,
        'epochs': 300,
        'batch_size': 32
    },
    'temporal': {
        'sequence_length': 20,
        'hidden_size': 64,
        'num_layers': 2,
        'dropout': 0.1,
        'learning_rate': 0.001,
        'epochs': 100,
        'batch_size': 32,
        'test_ratio': 0.2
    }
}

# Visualization settings
VIZ_CONFIG = {
    'figure_size': (16, 12),
    'dpi': 300,
    'font_size': 12,
    'title_size': 14,
    'label_size': 11,
    'legend_size': 10,
    'style': 'seaborn-v0_8-whitegrid',
    'color_palette': 'Set2',
    'save_format': 'png'
}

# Research parameters
RESEARCH_CONFIG = {
    'market_data_source': 'SPY',
    'analysis_period': '2005-2024',
    'anomaly_threshold_percentile': 95,
    'high_volatility_percentile': 90,
    'large_drawdown_threshold': -0.03,
    'clustering_methods': ['kmeans', 'hdbscan'],
    'evaluation_metrics': ['silhouette', 'calinski_harabasz', 'davies_bouldin']
}

def ensure_directories():
    """Create all necessary directories if they don't exist"""
    for dir_path in DIRS.values():
        dir_path.mkdir(parents=True, exist_ok=True)

def get_data_path():
    """Get the path to the main data file"""
    return str(DATA_FILES['dmnc_data'])

def get_output_path(filename):
    """Get the path for an output file"""
    return str(DIRS['outputs'] / filename)

def get_figure_path(filename):
    """Get the path for a figure file"""
    return str(DIRS['figures'] / filename)

def get_model_path(filename):
    """Get the path for a model file"""
    return str(DIRS['models'] / filename)

def get_report_path(filename):
    """Get the path for a report file"""
    return str(DIRS['reports'] / filename)

if __name__ == "__main__":
    ensure_directories()
    print("Project configuration loaded successfully!")
    print(f"Project root: {PROJECT_ROOT}")
    for name, path in DIRS.items():
        print(f"{name}: {path}")
