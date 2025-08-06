#!/usr/bin/env python3
"""
Scientific Visualization Module for dMNC Research
High-quality publication-ready figures with English labels
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import matplotlib.dates as mdates
from mpl_toolkits.axes_grid1 import make_axes_locatable
import warnings
warnings.filterwarnings('ignore')

from config import *

# Set the matplotlib style for publication quality
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    try:
        plt.style.use('seaborn-whitegrid')
    except:
        pass  # Use default style if seaborn styles are not available

plt.rcParams.update({
    'font.size': VIZ_CONFIG['font_size'],
    'axes.titlesize': VIZ_CONFIG['title_size'],
    'axes.labelsize': VIZ_CONFIG['label_size'],
    'xtick.labelsize': VIZ_CONFIG['label_size'],
    'ytick.labelsize': VIZ_CONFIG['label_size'],
    'legend.fontsize': VIZ_CONFIG['legend_size'],
    'figure.titlesize': VIZ_CONFIG['title_size'],
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'text.usetex': False,  # Set to True if LaTeX is available
    'figure.dpi': VIZ_CONFIG['dpi'],
    'savefig.dpi': VIZ_CONFIG['dpi'],
    'savefig.format': VIZ_CONFIG['save_format'],
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'lines.linewidth': 1.5,
    'axes.linewidth': 0.8,
    'patch.linewidth': 0.5,
    'lines.markersize': 4
})

class ScientificVisualizer:
    """Create publication-quality scientific visualizations"""
    
    def __init__(self):
        self.colors = plt.cm.Set2(np.linspace(0, 1, 8))
        self.market_colors = {
            'normal': '#2E86AB',    # Blue
            'stress': '#A23B72',    # Purple
            'crash': '#F18F01',     # Orange
            'recovery': '#C73E1D'   # Red
        }
        
    def plot_data_overview(self, matrices, dates, save_path=None):
        """Create comprehensive data overview figure"""
        fig = plt.figure(figsize=(20, 16))
        gs = GridSpec(4, 4, figure=fig, hspace=0.3, wspace=0.3)
        
        # Main title
        fig.suptitle('Dynamic Market Network Connectivity (dMNC) Dataset Overview', 
                    fontsize=18, fontweight='bold', y=0.95)
        
        # 1. Sample connectivity matrix heatmap
        ax1 = fig.add_subplot(gs[0, :2])
        sample_matrix = matrices[len(matrices)//2]  # Middle timepoint
        sample_date = dates[len(matrices)//2]
        
        im1 = ax1.imshow(sample_matrix, cmap='RdBu_r', aspect='auto', 
                        vmin=-1, vmax=1)
        ax1.set_title(f'Sample Connectivity Matrix\n({sample_date.strftime("%Y-%m-%d")})',
                     fontweight='bold')
        ax1.set_xlabel('Market Module Index')
        ax1.set_ylabel('Market Module Index')
        
        # Add colorbar
        divider1 = make_axes_locatable(ax1)
        cax1 = divider1.append_axes("right", size="5%", pad=0.1)
        cbar1 = plt.colorbar(im1, cax=cax1)
        cbar1.set_label('Correlation Coefficient', rotation=270, labelpad=20)
        
        # 2. Time series of key statistics
        ax2 = fig.add_subplot(gs[0, 2:])
        
        # Calculate time series statistics
        mean_connectivity = [np.mean(np.abs(m[np.triu_indices(m.shape[0], k=1)])) 
                           for m in matrices]
        max_connectivity = [np.max(np.abs(m)) for m in matrices]
        std_connectivity = [np.std(m[np.triu_indices(m.shape[0], k=1)]) 
                          for m in matrices]
        
        ax2.plot(dates, mean_connectivity, label='Mean |Correlation|', 
                color=self.colors[0], alpha=0.8)
        ax2_twin = ax2.twinx()
        ax2_twin.plot(dates, std_connectivity, label='Std Correlation', 
                     color=self.colors[1], alpha=0.8)
        
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Mean |Correlation|', color=self.colors[0])
        ax2_twin.set_ylabel('Std Correlation', color=self.colors[1])
        ax2.set_title('Connectivity Strength Over Time', fontweight='bold')
        
        # Format x-axis
        ax2.xaxis.set_major_locator(mdates.YearLocator(2))
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        
        # 3. Distribution of correlation values
        ax3 = fig.add_subplot(gs[1, :2])
        
        # Sample correlations from multiple timepoints
        sample_indices = np.linspace(0, len(matrices)-1, 10, dtype=int)
        all_correlations = []
        for idx in sample_indices:
            upper_tri = matrices[idx][np.triu_indices(matrices[idx].shape[0], k=1)]
            all_correlations.extend(upper_tri)
        
        ax3.hist(all_correlations, bins=50, alpha=0.7, density=True, 
                color=self.colors[2], edgecolor='black', linewidth=0.5)
        ax3.set_xlabel('Correlation Coefficient')
        ax3.set_ylabel('Density')
        ax3.set_title('Distribution of Pairwise Correlations', fontweight='bold')
        ax3.axvline(x=0, color='red', linestyle='--', alpha=0.7, label='Zero Correlation')
        ax3.legend()
        
        # 4. Network density over time
        ax4 = fig.add_subplot(gs[1, 2:])
        
        # Calculate network density (proportion of strong connections)
        thresholds = [0.3, 0.5, 0.7]
        for i, threshold in enumerate(thresholds):
            density_series = []
            for matrix in matrices:
                strong_connections = np.sum(np.abs(matrix) > threshold)
                total_connections = matrix.shape[0] * (matrix.shape[0] - 1) / 2
                density = strong_connections / total_connections
                density_series.append(density)
            
            ax4.plot(dates, density_series, label=f'|r| > {threshold}', 
                    color=self.colors[i+3], alpha=0.8)
        
        ax4.set_xlabel('Date')
        ax4.set_ylabel('Network Density')
        ax4.set_title('Network Density Evolution', fontweight='bold')
        ax4.legend()
        ax4.xaxis.set_major_locator(mdates.YearLocator(2))
        ax4.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45)
        
        # 5. Eigenvalue spectrum analysis
        ax5 = fig.add_subplot(gs[2, :2])
        
        # Sample eigenvalue analysis
        sample_eigenvals = []
        for idx in sample_indices[:5]:  # Use fewer samples for eigenvalue analysis
            eigenvals = np.linalg.eigvals(matrices[idx])
            eigenvals = np.real(eigenvals)
            eigenvals = np.sort(eigenvals)[::-1]
            sample_eigenvals.append(eigenvals[:20])  # Top 20 eigenvalues
        
        for i, eigenvals in enumerate(sample_eigenvals):
            ax5.plot(range(len(eigenvals)), eigenvals, 
                    alpha=0.7, linewidth=1.5, 
                    label=f'{dates[sample_indices[i]].strftime("%Y")}')
        
        ax5.set_xlabel('Eigenvalue Rank')
        ax5.set_ylabel('Eigenvalue')
        ax5.set_title('Leading Eigenvalue Spectrum', fontweight='bold')
        ax5.legend()
        ax5.set_yscale('log')
        
        # 6. Matrix symmetry and quality metrics
        ax6 = fig.add_subplot(gs[2, 2:])
        
        # Calculate matrix quality metrics
        symmetry_errors = []
        condition_numbers = []
        
        for matrix in matrices[::50]:  # Sample every 50th matrix
            # Symmetry error
            sym_error = np.mean(np.abs(matrix - matrix.T))
            symmetry_errors.append(sym_error)
            
            # Condition number
            try:
                cond_num = np.linalg.cond(matrix)
                if np.isfinite(cond_num):
                    condition_numbers.append(cond_num)
                else:
                    condition_numbers.append(np.nan)
            except:
                condition_numbers.append(np.nan)
        
        sample_dates = dates[::50][:len(symmetry_errors)]
        
        ax6.plot(sample_dates, symmetry_errors, 'o-', 
                label='Symmetry Error', color=self.colors[0])
        ax6_twin = ax6.twinx()
        ax6_twin.plot(sample_dates, condition_numbers, 's-', 
                     label='Condition Number', color=self.colors[1], alpha=0.7)
        
        ax6.set_xlabel('Date')
        ax6.set_ylabel('Symmetry Error', color=self.colors[0])
        ax6_twin.set_ylabel('Condition Number', color=self.colors[1])
        ax6.set_title('Matrix Quality Metrics', fontweight='bold')
        ax6_twin.set_yscale('log')
        
        # 7. Summary statistics table
        ax7 = fig.add_subplot(gs[3, :])
        ax7.axis('off')
        
        # Create summary statistics
        n_matrices, n_nodes, _ = matrices.shape
        date_range = f"{dates[0].strftime('%Y-%m-%d')} to {dates[-1].strftime('%Y-%m-%d')}"
        
        stats_data = [
            ['Dataset Dimension', f'{n_matrices} × {n_nodes} × {n_nodes}'],
            ['Time Period', date_range],
            ['Sampling Frequency', f'{len(matrices)/(dates[-1]-dates[0]).days:.2f} matrices/day'],
            ['Mean |Correlation|', f'{np.mean(mean_connectivity):.3f} ± {np.std(mean_connectivity):.3f}'],
            ['Network Density (|r|>0.3)', f'{np.mean([np.sum(np.abs(m)>0.3)/(m.shape[0]*(m.shape[0]-1)/2) for m in matrices[::100]]):.3f}'],
            ['Data Completeness', f'{(1-np.isnan(matrices).sum()/matrices.size)*100:.1f}%'],
        ]
        
        table = ax7.table(cellText=stats_data,
                         colLabels=['Metric', 'Value'],
                         cellLoc='center',
                         loc='center',
                         colWidths=[0.3, 0.4])
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1, 2)
        
        # Style the table
        for i in range(len(stats_data) + 1):
            for j in range(2):
                cell = table[(i, j)]
                if i == 0:  # Header
                    cell.set_facecolor('#4472C4')
                    cell.set_text_props(weight='bold', color='white')
                else:
                    cell.set_facecolor('#F2F2F2' if i % 2 == 0 else 'white')
                cell.set_edgecolor('gray')
        
        ax7.set_title('Dataset Summary Statistics', fontweight='bold', pad=20)
        
        # Save figure
        if save_path is None:
            save_path = get_figure_path('data_overview.png')
        
        ensure_directories()
        plt.savefig(save_path, dpi=VIZ_CONFIG['dpi'], bbox_inches='tight')
        plt.close()
        
        print(f"Data overview figure saved to {save_path}")
        return save_path
    
    def plot_clustering_analysis(self, embeddings, clustering_results, method_name, save_path=None):
        """Create clustering analysis visualization"""
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.3)
        
        fig.suptitle(f'{method_name} Clustering Analysis Results', 
                    fontsize=18, fontweight='bold', y=0.95)
        
        # 1. Clustering metrics vs number of clusters
        ax1 = fig.add_subplot(gs[0, :2])
        
        k_values = clustering_results['k_values']
        sil_scores = clustering_results['silhouette_scores']
        cal_scores = clustering_results['calinski_scores']
        db_scores = clustering_results['davies_bouldin_scores']
        
        # Normalize scores for comparison
        sil_norm = np.array(sil_scores)
        cal_norm = np.array(cal_scores) / np.max(cal_scores)
        db_norm = 1 - (np.array(db_scores) / np.max(db_scores))  # Invert DB score
        
        ax1.plot(k_values, sil_norm, 'o-', label='Silhouette Score', 
                linewidth=2, markersize=6, color=self.colors[0])
        ax1.plot(k_values, cal_norm, 's-', label='Calinski-Harabasz (norm)', 
                linewidth=2, markersize=6, color=self.colors[1])
        ax1.plot(k_values, db_norm, '^-', label='Davies-Bouldin (inv norm)', 
                linewidth=2, markersize=6, color=self.colors[2])
        
        # Highlight best k
        best_k = clustering_results['best_k']
        best_idx = k_values.index(best_k)
        ax1.axvline(x=best_k, color='red', linestyle='--', alpha=0.7, 
                   label=f'Optimal k = {best_k}')
        ax1.plot(best_k, sil_norm[best_idx], 'ro', markersize=10, alpha=0.7)
        
        ax1.set_xlabel('Number of Clusters (k)')
        ax1.set_ylabel('Normalized Score')
        ax1.set_title('Clustering Quality Metrics', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Best clustering visualization (PCA projection)
        ax2 = fig.add_subplot(gs[0, 2:])
        
        from sklearn.decomposition import PCA
        pca_viz = PCA(n_components=2)
        embeddings_2d = pca_viz.fit_transform(embeddings)
        
        best_labels = clustering_results['labels'][best_k]
        unique_labels = np.unique(best_labels)
        
        scatter_colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = best_labels == label
            ax2.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                       c=[scatter_colors[i]], alpha=0.7, s=20, 
                       label=f'Cluster {label}' if label != -1 else 'Noise')
        
        ax2.set_xlabel(f'PC1 ({pca_viz.explained_variance_ratio_[0]:.1%} variance)')
        ax2.set_ylabel(f'PC2 ({pca_viz.explained_variance_ratio_[1]:.1%} variance)')
        ax2.set_title(f'Optimal Clustering (k={best_k})\nPCA Projection', fontweight='bold')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 3. Silhouette analysis for best clustering
        ax3 = fig.add_subplot(gs[1, :2])
        
        from sklearn.metrics import silhouette_samples
        silhouette_avg = sil_scores[best_idx]
        sample_silhouette_values = silhouette_samples(embeddings, best_labels)
        
        y_lower = 10
        for i, label in enumerate(unique_labels):
            if label == -1:  # Skip noise points for silhouette analysis
                continue
                
            cluster_silhouette_values = sample_silhouette_values[best_labels == label]
            cluster_silhouette_values.sort()
            
            size_cluster = cluster_silhouette_values.shape[0]
            y_upper = y_lower + size_cluster
            
            color = scatter_colors[i]
            ax3.fill_betweenx(np.arange(y_lower, y_upper),
                             0, cluster_silhouette_values,
                             facecolor=color, edgecolor=color, alpha=0.7)
            
            ax3.text(-0.05, y_lower + 0.5 * size_cluster, str(label))
            y_lower = y_upper + 10
        
        ax3.set_xlabel('Silhouette Coefficient Values')
        ax3.set_ylabel('Cluster Label')
        ax3.set_title(f'Silhouette Analysis (k={best_k})', fontweight='bold')
        
        # Add average silhouette score line
        ax3.axvline(x=silhouette_avg, color="red", linestyle="--", 
                   label=f'Average Score: {silhouette_avg:.3f}')
        ax3.legend()
        
        # 4. Cluster characteristics heatmap
        ax4 = fig.add_subplot(gs[1, 2:])
        
        # Calculate cluster centroids
        cluster_centroids = []
        cluster_labels_for_heatmap = []
        
        for label in unique_labels:
            if label == -1:  # Skip noise
                continue
            mask = best_labels == label
            centroid = np.mean(embeddings[mask], axis=0)
            cluster_centroids.append(centroid)
            cluster_labels_for_heatmap.append(f'Cluster {label}')
        
        if cluster_centroids:
            centroids_matrix = np.array(cluster_centroids)
            
            # Select a subset of features for visualization
            n_features_show = min(20, centroids_matrix.shape[1])
            feature_indices = np.linspace(0, centroids_matrix.shape[1]-1, n_features_show, dtype=int)
            centroids_subset = centroids_matrix[:, feature_indices]
            
            im4 = ax4.imshow(centroids_subset, aspect='auto', cmap='RdBu_r')
            ax4.set_yticks(range(len(cluster_labels_for_heatmap)))
            ax4.set_yticklabels(cluster_labels_for_heatmap)
            ax4.set_xlabel('Feature Index')
            ax4.set_title('Cluster Centroids Heatmap', fontweight='bold')
            
            # Add colorbar
            divider4 = make_axes_locatable(ax4)
            cax4 = divider4.append_axes("right", size="5%", pad=0.1)
            cbar4 = plt.colorbar(im4, cax=cax4)
            cbar4.set_label('Feature Value', rotation=270, labelpad=20)
        
        # 5. Cluster size distribution
        ax5 = fig.add_subplot(gs[2, :2])
        
        cluster_sizes = []
        cluster_labels_bar = []
        
        for label in unique_labels:
            size = np.sum(best_labels == label)
            if label != -1:
                cluster_sizes.append(size)
                cluster_labels_bar.append(f'Cluster {label}')
            else:
                # Show noise points separately
                ax5.bar(len(cluster_sizes), size, color='gray', alpha=0.7, 
                       label='Noise Points')
        
        if cluster_sizes:
            bars = ax5.bar(range(len(cluster_sizes)), cluster_sizes, 
                          color=scatter_colors[:len(cluster_sizes)], alpha=0.7)
            ax5.set_xticks(range(len(cluster_labels_bar)))
            ax5.set_xticklabels(cluster_labels_bar, rotation=45)
        
        ax5.set_ylabel('Number of Points')
        ax5.set_title('Cluster Size Distribution', fontweight='bold')
        
        # Add value labels on bars
        for i, (bar, size) in enumerate(zip(bars, cluster_sizes)):
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{size}', ha='center', va='bottom')
        
        # 6. Method comparison table
        ax6 = fig.add_subplot(gs[2, 2:])
        ax6.axis('off')
        
        # Create performance summary
        perf_data = [
            ['Optimal k', f'{best_k}'],
            ['Silhouette Score', f'{silhouette_avg:.3f}'],
            ['Calinski-Harabasz', f'{cal_scores[best_idx]:.1f}'],
            ['Davies-Bouldin', f'{db_scores[best_idx]:.3f}'],
            ['Number of Clusters', f'{len(unique_labels[unique_labels != -1])}'],
            ['Noise Points', f'{np.sum(best_labels == -1)} ({np.sum(best_labels == -1)/len(best_labels)*100:.1f}%)'],
        ]
        
        table = ax6.table(cellText=perf_data,
                         colLabels=['Metric', 'Value'],
                         cellLoc='center',
                         loc='center',
                         colWidths=[0.4, 0.3])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 1.8)
        
        # Style the table
        for i in range(len(perf_data) + 1):
            for j in range(2):
                cell = table[(i, j)]
                if i == 0:  # Header
                    cell.set_facecolor('#4472C4')
                    cell.set_text_props(weight='bold', color='white')
                else:
                    cell.set_facecolor('#F2F2F2' if i % 2 == 0 else 'white')
                cell.set_edgecolor('gray')
        
        ax6.set_title(f'{method_name} Performance Summary', fontweight='bold', pad=20)
        
        # Save figure
        if save_path is None:
            save_path = get_figure_path(f'{method_name.lower()}_clustering.png')
        
        ensure_directories()
        plt.savefig(save_path, dpi=VIZ_CONFIG['dpi'], bbox_inches='tight')
        plt.close()
        
        print(f"Clustering analysis figure saved to {save_path}")
        return save_path
    
    def plot_model_training(self, training_losses, validation_losses=None, 
                           model_name="Model", save_path=None):
        """Plot model training curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        fig.suptitle(f'{model_name} Training Progress', 
                    fontsize=16, fontweight='bold')
        
        # Training loss curve
        epochs = range(1, len(training_losses) + 1)
        ax1.plot(epochs, training_losses, 'b-', linewidth=2, 
                label='Training Loss', alpha=0.8)
        
        if validation_losses is not None:
            ax1.plot(epochs, validation_losses, 'r-', linewidth=2, 
                    label='Validation Loss', alpha=0.8)
        
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss Curve', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale('log')
        
        # Loss distribution/statistics
        ax2.hist(training_losses[-50:], bins=20, alpha=0.7, 
                label='Last 50 Epochs', color=self.colors[0])
        ax2.axvline(x=np.mean(training_losses[-50:]), color='red', 
                   linestyle='--', label=f'Mean: {np.mean(training_losses[-50:]):.4f}')
        ax2.set_xlabel('Loss Value')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Recent Loss Distribution', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        if save_path is None:
            save_path = get_figure_path(f'{model_name.lower()}_training.png')
        
        ensure_directories()
        plt.savefig(save_path, dpi=VIZ_CONFIG['dpi'], bbox_inches='tight')
        plt.close()
        
        print(f"Training curve saved to {save_path}")
        return save_path

def create_method_comparison_figure(all_results, save_path=None):
    """Create comprehensive comparison of all methods"""
    fig = plt.figure(figsize=(20, 16))
    gs = GridSpec(4, 3, figure=fig, hspace=0.4, wspace=0.3)
    
    fig.suptitle('Comprehensive Method Comparison\nUnsupervised Market Crash Precursor Detection', 
                fontsize=18, fontweight='bold', y=0.95)
    
    visualizer = ScientificVisualizer()
    
    # Extract results for comparison
    methods = list(all_results.keys())
    colors = visualizer.colors[:len(methods)]
    
    # 1. Performance metrics comparison
    ax1 = fig.add_subplot(gs[0, :])
    
    metrics = ['Silhouette Score', 'Anomaly Detection Rate', 'Computational Time (relative)']
    method_scores = {method: [] for method in methods}
    
    # This would be populated with actual results
    # For now, using placeholder values
    for method in methods:
        method_scores[method] = [0.7, 0.65, 1.0]  # Placeholder
    
    x = np.arange(len(metrics))
    width = 0.8 / len(methods)
    
    for i, method in enumerate(methods):
        offset = (i - len(methods)/2 + 0.5) * width
        bars = ax1.bar(x + offset, method_scores[method], width, 
                      label=method, color=colors[i], alpha=0.8)
        
        # Add value labels
        for bar, value in zip(bars, method_scores[method]):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.2f}', ha='center', va='bottom', fontsize=10)
    
    ax1.set_xlabel('Performance Metrics')
    ax1.set_ylabel('Score')
    ax1.set_title('Method Performance Comparison', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.legend()
    ax1.set_ylim(0, 1.1)
    
    # Save figure
    if save_path is None:
        save_path = get_figure_path('comprehensive_comparison.png')
    
    ensure_directories()
    plt.savefig(save_path, dpi=VIZ_CONFIG['dpi'], bbox_inches='tight')
    plt.close()
    
    print(f"Comprehensive comparison figure saved to {save_path}")
    return save_path

if __name__ == "__main__":
    # Test visualization
    visualizer = ScientificVisualizer()
    print("Scientific visualization module loaded successfully!")
    print("Available methods:")
    print("- plot_data_overview()")
    print("- plot_clustering_analysis()")
    print("- plot_model_training()")
    print("- create_method_comparison_figure()")
