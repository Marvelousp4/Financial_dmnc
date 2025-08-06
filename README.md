# Dynamic Market Network Connectivity (dMNC) Analysis

## Unsupervised Market Crash Precursor Detection Based on Dynamic Market Network Connectivity Graph

### Overview

This project implements a comprehensive analysis framework for detecting market crash precursors using dynamic market network connectivity graphs. The approach combines traditional statistical methods with advanced graph neural networks and temporal modeling to identify anomalous market states without requiring labeled crash data.

### Project Structure

```
dmnc/
├── data/                           # Raw and processed data
│   └── sliding_etf_dfnc_2005_2024_all.npz
├── src/                           # Source code modules
│   ├── graph_features.py         # Graph feature extraction and caching
│   ├── visualization.py          # Scientific visualization utilities
│   ├── step1_baseline.py         # Baseline vectorization analysis
│   ├── step2_gcn.py              # Graph Convolutional Network analysis
│   ├── step3_dgi.py              # Deep Graph Infomax analysis
│   └── step4_temporal.py         # Temporal LSTM analysis
├── figures/                       # Generated publication-quality figures
├── outputs/                       # Analysis results and cached features
├── models/                        # Trained model weights
├── reports/                       # Generated research reports
├── notebooks/                     # Jupyter notebooks (if any)
├── config.py                      # Project configuration
└── run_pipeline.py               # Main execution script
```

### Methodology

The project implements four complementary approaches:

#### 1. Baseline Analysis (`step1_baseline.py`)
- **Method**: Matrix vectorization with PCA and clustering
- **Features**: Statistical graph properties (connectivity strength, topology)
- **Clustering**: K-means and HDBSCAN with silhouette optimization
- **Purpose**: Establish baseline performance for comparison

#### 2. Graph Convolutional Network (`step2_gcn.py`)
- **Method**: Multi-layer GCN with global pooling
- **Architecture**: 3-layer GCN with self-supervised training
- **Advantages**: Preserves graph topological structure
- **Purpose**: Learn graph-level representations maintaining connectivity patterns

#### 3. Deep Graph Infomax (`step3_dgi.py`)
- **Method**: Self-supervised representation learning
- **Principle**: Mutual information maximization between local and global features
- **Training**: Contrastive learning with positive/negative samples
- **Purpose**: Advanced graph embedding without supervision

#### 4. Temporal Dynamic Analysis (`step4_temporal.py`)
- **Method**: LSTM autoencoder for sequence modeling
- **Input**: Graph embeddings from previous steps
- **Detection**: Reconstruction error-based anomaly identification
- **Purpose**: Capture temporal dynamics and market state transitions

### Requirements

#### Environment Setup
```bash
# Create conda environment
conda create -n financial_dmnc python=3.9
conda activate financial_dmnc

# Install dependencies
pip install torch torchvision torchaudio
pip install torch-geometric
pip install numpy pandas matplotlib seaborn scikit-learn
pip install hdbscan yfinance scipy
```

#### Hardware Requirements
- **Memory**: Minimum 8GB RAM (16GB recommended)
- **Storage**: ~2GB for data and results
- **GPU**: Optional (CUDA-compatible for faster training)
- **CPU**: Multi-core processor recommended

### Usage

#### Quick Start
```bash
# Activate environment
conda activate financial_dmnc

# Run complete pipeline
cd /path/to/dmnc
python run_pipeline.py
```

#### Step-by-step Execution
```bash
# Run individual steps
python src/step1_baseline.py     # Baseline analysis
python src/step2_gcn.py          # GCN analysis  
python src/step3_dgi.py          # DGI analysis
python src/step4_temporal.py     # Temporal analysis
```

#### Configuration
Edit `config.py` to modify:
- Model hyperparameters
- File paths
- Visualization settings
- Analysis parameters

### Data Description

The dataset (`sliding_etf_dfnc_2005_2024_all.npz`) contains:
- **Dimensions**: 4,625 × 135 × 135
- **Content**: Time series of correlation matrices
- **Period**: 2005-2024
- **Frequency**: Daily sliding windows
- **Size**: ~643 MB

Each 135×135 matrix represents pairwise correlations between market modules at a specific time window.

### Key Features

#### 1. Modular Design
- Each analysis step is self-contained
- Results are cached for reuse
- Flexible pipeline execution

#### 2. Scientific Visualization
- Publication-quality figures
- Comprehensive analysis plots
- English labels and annotations
- High-resolution output (300 DPI)

#### 3. Reproducibility
- Fixed random seeds
- Version-controlled configuration
- Comprehensive logging
- Result archiving

#### 4. Performance Optimization
- Feature caching and reuse
- Efficient graph data structures
- Memory-optimized processing
- GPU acceleration support

### Results and Outputs

#### Generated Files
- **Figures**: `figures/*.png` - Publication-ready visualizations
- **Models**: `models/*.pth` - Trained neural network weights
- **Results**: `outputs/*.npz` - Analysis results and cached features
- **Reports**: `reports/*.md` - Comprehensive analysis reports

#### Key Metrics
- **Clustering Quality**: Silhouette scores for regime identification
- **Anomaly Detection**: Reconstruction error-based detection rates
- **Market Correlation**: Overlap with actual market stress periods
- **Computational Efficiency**: Execution time and resource usage

### Research Applications

#### 1. Financial Risk Management
- Early warning systems for systemic risk
- Real-time market monitoring
- Portfolio risk assessment

#### 2. Academic Research
- Graph neural network benchmarking
- Financial network analysis
- Market microstructure studies

#### 3. Regulatory Oversight
- Financial stability monitoring
- Systemic risk surveillance
- Policy impact assessment

### Citation

If you use this code or methodology in your research, please cite:

```bibtex
@misc{dmnc2024,
  title={Unsupervised Market Crash Precursor Detection Based on Dynamic Market Network Connectivity},
  author={[Your Name]},
  year={2024},
  note={GitHub repository},
  url={https://github.com/yourusername/dmnc}
}
```

### License

This project is licensed under the MIT License - see the LICENSE file for details.

### Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

### Support

For questions or issues:
- Check the documentation in `reports/`
- Review the configuration in `config.py`
- Examine log outputs for debugging
- Contact the maintainer

### Acknowledgments

- Data providers for market connectivity matrices
- PyTorch Geometric team for graph neural network framework
- Scientific Python community for foundational libraries

---

*Last updated: December 2024*
