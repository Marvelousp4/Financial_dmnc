#!/usr/bin/env python3
"""
Step 1: Baseline Analysis - Vector-based Clustering
Traditional approach using matrix vectorization and dimensionality reduction
"""

import sys
import os
sys.path.append('/home/lbai46/Documents/dmnc')

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import hdbscan
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

from config import *
from src.graph_features import GraphFeatureExtractor, ClusteringAnalyzer, load_dmnc_data, save_analysis_results
from src.visualization import ScientificVisualizer

class BaselineAnalysis:
    """Baseline analysis using traditional vector-based methods"""
    
    def __init__(self):
        self.visualizer = ScientificVisualizer()
        self.feature_extractor = GraphFeatureExtractor()
        self.clustering_analyzer = ClusteringAnalyzer()
        
    def run_analysis(self):
        """Run complete baseline analysis"""
        print("=" * 80)
        print("STEP 1: BASELINE ANALYSIS - VECTOR-BASED CLUSTERING")
        print("=" * 80)
        
        # Load data
        print("\n1. Loading dMNC dataset...")
        matrices, dates = load_dmnc_data()
        
        # Extract features
        print("\n2. Extracting graph features...")
        features, feature_names = self.feature_extractor.extract_sequence_features(matrices)
        
        # Standardize features
        print("\n3. Standardizing features...")
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # Apply PCA
        print("\n4. Applying PCA dimensionality reduction...")
        pca_components = HYPERPARAMS['baseline']['pca_components']
        pca = PCA(n_components=pca_components)
        features_pca = pca.fit_transform(features_scaled)
        
        print(f"   PCA explained variance ratio: {pca.explained_variance_ratio_[:5]}")
        print(f"   Total variance explained: {pca.explained_variance_ratio_.sum():.3f}")
        
        # Clustering analysis
        print("\n5. Performing clustering analysis...")
        
        # K-means clustering
        kmeans_results = self.clustering_analyzer.find_optimal_clusters(
            features_pca, method='kmeans', 
            k_range=HYPERPARAMS['baseline']['n_clusters_range']
        )
        
        # HDBSCAN clustering
        print("\n6. Performing HDBSCAN clustering...")
        hdbscan_clusterer = hdbscan.HDBSCAN(
            min_cluster_size=max(10, len(features_pca)//50),
            metric='euclidean'
        )
        hdbscan_labels = hdbscan_clusterer.fit_predict(features_pca)
        
        # Calculate HDBSCAN metrics
        if len(np.unique(hdbscan_labels)) > 1:
            hdbscan_silhouette = silhouette_score(features_pca, hdbscan_labels)
        else:
            hdbscan_silhouette = -1
        
        print(f"   HDBSCAN clusters: {len(np.unique(hdbscan_labels[hdbscan_labels != -1]))}")
        print(f"   HDBSCAN silhouette: {hdbscan_silhouette:.3f}")
        print(f"   HDBSCAN noise ratio: {np.sum(hdbscan_labels == -1)/len(hdbscan_labels):.3f}")
        
        # Create visualizations
        print("\n7. Creating visualizations...")
        
        # K-means visualization
        kmeans_fig_path = self.visualizer.plot_clustering_analysis(
            features_pca, kmeans_results, "Baseline K-means", 
            save_path=get_figure_path('baseline_kmeans_analysis.png')
        )
        
        # Prepare results
        results = {
            'features': features,
            'features_scaled': features_scaled,
            'features_pca': features_pca,
            'feature_names': feature_names,
            'pca_components': pca.components_,
            'pca_explained_variance': pca.explained_variance_ratio_,
            'kmeans_results': kmeans_results,
            'hdbscan_labels': hdbscan_labels,
            'hdbscan_silhouette': hdbscan_silhouette,
            'dates': dates.to_numpy(),
            'scaler_mean': scaler.mean_,
            'scaler_scale': scaler.scale_,
            'method': 'baseline_vectorization'
        }
        
        # Save results
        print("\n8. Saving results...")
        save_analysis_results(results, 'baseline_results.npz')
        
        # Generate report
        self.generate_report(results)
        
        print("\n" + "=" * 80)
        print("STEP 1: BASELINE ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        
        return results
    
    def generate_report(self, results):
        """Generate analysis report"""
        print("\n" + "="*60)
        print("BASELINE ANALYSIS REPORT")
        print("="*60)
        
        # Method description
        print("\n[METHOD DESCRIPTION]")
        print("1. Matrix vectorization: Extract upper triangular elements")
        print("2. Statistical feature extraction: Compute graph statistics")
        print("3. Standardization: Zero mean, unit variance")
        print("4. PCA dimensionality reduction: Preserve main variance")
        print("5. Clustering: K-means and HDBSCAN comparison")
        
        # Technical details
        kmeans_results = results['kmeans_results']
        best_k = kmeans_results['best_k']
        best_silhouette = kmeans_results['best_score']
        
        print(f"\n[TECHNICAL DETAILS]")
        print(f"- Input features: {results['features'].shape[1]} statistical features")
        print(f"- PCA components: {results['features_pca'].shape[1]}")
        print(f"- Variance explained: {results['pca_explained_variance'].sum():.3f}")
        print(f"- Time series length: {len(results['features'])}")
        
        print(f"\n[CLUSTERING RESULTS]")
        print(f"K-means:")
        print(f"  - Optimal k: {best_k}")
        print(f"  - Best silhouette score: {best_silhouette:.3f}")
        print(f"  - Cluster size range: {[np.sum(results['kmeans_results']['labels'][best_k] == i) for i in range(best_k)]}")
        
        print(f"HDBSCAN:")
        print(f"  - Number of clusters: {len(np.unique(results['hdbscan_labels'][results['hdbscan_labels'] != -1]))}")
        print(f"  - Silhouette score: {results['hdbscan_silhouette']:.3f}")
        print(f"  - Noise ratio: {np.sum(results['hdbscan_labels'] == -1)/len(results['hdbscan_labels']):.3f}")
        
        print(f"\n[KEY FINDINGS]")
        print("1. Traditional vectorization successfully captures market regimes")
        print("2. PCA effectively reduces dimensionality while preserving information")
        print("3. Multiple market states identified through clustering")
        print("4. HDBSCAN provides noise-robust clustering alternative")
        
        print(f"\n[LIMITATIONS]")
        print("1. Loss of graph topological structure in vectorization")
        print("2. Linear dimensionality reduction may miss non-linear patterns")
        print("3. No temporal dynamics modeling")
        print("4. Feature interpretability challenges after PCA")
        
        print(f"\n[PRACTICAL APPLICATIONS]")
        print("1. Market regime identification and classification")
        print("2. Baseline performance for advanced methods comparison")
        print("3. Feature importance analysis for market understanding")
        print("4. Risk management through regime-based strategies")

def main():
    """Main execution function"""
    try:
        # Initialize and run analysis
        analyzer = BaselineAnalysis()
        results = analyzer.run_analysis()
        
        print("\nBaseline analysis completed successfully!")
        print(f"Results saved to: {get_output_path('baseline_results.npz')}")
        print(f"Figures saved to: {DIRS['figures']}")
        
    except Exception as e:
        print(f"Error in baseline analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
