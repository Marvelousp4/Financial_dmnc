#!/usr/bin/env python3
"""
Shared Graph Feature Extraction Module
Provides reusable graph feature extraction and embedding functionality
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
import hdbscan
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import pickle
import os
from typing import Tuple, Dict, List, Optional, Union
import warnings
warnings.filterwarnings('ignore')

from config import *

class GraphFeatureExtractor:
    """Extract statistical and topological features from graph matrices"""
    
    def __init__(self, save_features=True):
        self.save_features = save_features
        self.features_cache = {}
        self.feature_names = []
        
    def extract_statistical_features(self, matrix: np.ndarray) -> np.ndarray:
        """Extract statistical features from connectivity matrix"""
        # Ensure symmetry
        matrix = (matrix + matrix.T) / 2
        
        features = []
        feature_names = []
        
        # Connection strength statistics
        upper_tri = matrix[np.triu_indices(matrix.shape[0], k=1)]
        features.extend([
            np.mean(upper_tri),           # Mean connection strength
            np.std(upper_tri),            # Connection strength std
            np.median(upper_tri),         # Median connection strength
            np.percentile(upper_tri, 90), # 90th percentile
            np.percentile(upper_tri, 10), # 10th percentile
            np.percentile(upper_tri, 75), # 75th percentile
            np.percentile(upper_tri, 25), # 25th percentile
            np.max(upper_tri),            # Maximum connection
            np.min(upper_tri),            # Minimum connection
        ])
        feature_names.extend([
            'mean_strength', 'std_strength', 'median_strength',
            'p90_strength', 'p10_strength', 'p75_strength', 'p25_strength',
            'max_strength', 'min_strength'
        ])
        
        # Skewness and kurtosis
        from scipy import stats
        features.extend([
            stats.skew(upper_tri),        # Skewness
            stats.kurtosis(upper_tri),    # Kurtosis
        ])
        feature_names.extend(['skewness', 'kurtosis'])
        
        return np.array(features), feature_names
    
    def extract_topological_features(self, matrix: np.ndarray, threshold: float = 0.1) -> np.ndarray:
        """Extract topological features from connectivity matrix"""
        abs_matrix = np.abs(matrix)
        features = []
        feature_names = []
        
        # Degree-related features
        degrees = np.sum(abs_matrix > threshold, axis=1)
        features.extend([
            np.mean(degrees),             # Average degree
            np.std(degrees),              # Degree standard deviation
            np.max(degrees),              # Maximum degree
            np.min(degrees),              # Minimum degree
        ])
        feature_names.extend(['avg_degree', 'std_degree', 'max_degree', 'min_degree'])
        
        # Weighted degree
        weighted_degrees = np.sum(abs_matrix, axis=1)
        features.extend([
            np.mean(weighted_degrees),    # Average weighted degree
            np.std(weighted_degrees),     # Weighted degree std
        ])
        feature_names.extend(['avg_weighted_degree', 'std_weighted_degree'])
        
        # Network density
        binary_matrix = (abs_matrix > threshold).astype(int)
        density = np.mean(binary_matrix)
        features.append(density)
        feature_names.append('network_density')
        
        # Clustering coefficient approximation
        features.append(np.mean(abs_matrix > 0.3))  # High-strength density
        feature_names.append('high_strength_density')
        
        return np.array(features), feature_names
    
    def extract_spectral_features(self, matrix: np.ndarray) -> np.ndarray:
        """Extract spectral features from connectivity matrix"""
        features = []
        feature_names = []
        
        try:
            # Eigenvalue analysis
            eigenvals = np.linalg.eigvals(matrix)
            eigenvals = eigenvals.real  # Take real part
            eigenvals = np.sort(eigenvals)[::-1]  # Sort in descending order
            
            features.extend([
                eigenvals[0],                 # Largest eigenvalue
                eigenvals[-1],                # Smallest eigenvalue
                np.std(eigenvals),            # Eigenvalue spread
                np.sum(eigenvals > 0),        # Number of positive eigenvalues
                np.trace(matrix),             # Trace (sum of diagonal)
            ])
            feature_names.extend([
                'max_eigenval', 'min_eigenval', 'eigenval_spread',
                'n_positive_eigenvals', 'trace'
            ])
            
            # Spectral gap
            if len(eigenvals) > 1:
                spectral_gap = eigenvals[0] - eigenvals[1]
                features.append(spectral_gap)
                feature_names.append('spectral_gap')
            else:
                features.append(0)
                feature_names.append('spectral_gap')
                
        except:
            # If eigenvalue computation fails, use zeros
            features.extend([0, 0, 0, 0, 0, 0])
            feature_names.extend([
                'max_eigenval', 'min_eigenval', 'eigenval_spread',
                'n_positive_eigenvals', 'trace', 'spectral_gap'
            ])
        
        return np.array(features), feature_names
    
    def extract_all_features(self, matrix: np.ndarray) -> np.ndarray:
        """Extract all types of features from a single matrix"""
        stat_features, stat_names = self.extract_statistical_features(matrix)
        topo_features, topo_names = self.extract_topological_features(matrix)
        spec_features, spec_names = self.extract_spectral_features(matrix)
        
        all_features = np.concatenate([stat_features, topo_features, spec_features])
        all_names = stat_names + topo_names + spec_names
        
        if not self.feature_names:  # Store feature names on first call
            self.feature_names = all_names
        
        return all_features
    
    def extract_sequence_features(self, matrices: np.ndarray, save_path: Optional[str] = None) -> np.ndarray:
        """Extract features from a sequence of matrices"""
        print(f"Extracting graph features from {len(matrices)} matrices...")
        
        # Check if cached features exist
        cache_path = save_path or get_output_path('graph_features.npz')
        
        if os.path.exists(cache_path):
            print(f"Loading cached features from {cache_path}")
            data = np.load(cache_path, allow_pickle=True)
            return data['features'], data['feature_names'].tolist()
        
        features = []
        for t in range(len(matrices)):
            if t % 500 == 0:
                print(f"  Progress: {t}/{len(matrices)} ({t/len(matrices)*100:.1f}%)")
            
            matrix_features = self.extract_all_features(matrices[t])
            features.append(matrix_features)
        
        features = np.array(features)
        
        # Save features for reuse
        if self.save_features:
            ensure_directories()
            np.savez(cache_path, 
                    features=features, 
                    feature_names=np.array(self.feature_names))
            print(f"Saved graph features to {cache_path}")
        
        print(f"Feature extraction complete. Shape: {features.shape}")
        return features, self.feature_names

class GraphEmbeddingManager:
    """Manage graph embeddings and provide caching functionality"""
    
    def __init__(self):
        self.embeddings_cache = {}
        
    def load_or_create_embeddings(self, method: str, matrices: np.ndarray, 
                                 force_recreate: bool = False) -> np.ndarray:
        """Load cached embeddings or create new ones"""
        cache_file = get_output_path(f'{method}_embeddings.npz')
        
        if os.path.exists(cache_file) and not force_recreate:
            print(f"Loading cached {method} embeddings from {cache_file}")
            data = np.load(cache_file, allow_pickle=True)
            return data['embeddings']
        
        print(f"Creating new {method} embeddings...")
        
        if method == 'statistical':
            extractor = GraphFeatureExtractor()
            embeddings, _ = extractor.extract_sequence_features(matrices)
            
        elif method == 'pca':
            # Use statistical features + PCA
            extractor = GraphFeatureExtractor()
            features, _ = extractor.extract_sequence_features(matrices)
            
            # Apply PCA
            pca = PCA(n_components=HYPERPARAMS['baseline']['pca_components'])
            embeddings = pca.fit_transform(features)
            
            # Save PCA model
            pca_path = get_model_path('pca_model.pkl')
            with open(pca_path, 'wb') as f:
                pickle.dump(pca, f)
                
        else:
            raise ValueError(f"Unknown embedding method: {method}")
        
        # Cache the embeddings
        ensure_directories()
        np.savez(cache_file, embeddings=embeddings)
        print(f"Saved {method} embeddings to {cache_file}")
        
        return embeddings
    
    def get_embedding_info(self, embeddings: np.ndarray) -> Dict:
        """Get information about embeddings"""
        return {
            'shape': embeddings.shape,
            'mean': embeddings.mean(),
            'std': embeddings.std(),
            'min': embeddings.min(),
            'max': embeddings.max(),
            'n_samples': len(embeddings),
            'n_features': embeddings.shape[1] if len(embeddings.shape) > 1 else 1
        }

class ClusteringAnalyzer:
    """Perform clustering analysis with caching"""
    
    def __init__(self):
        self.clustering_cache = {}
    
    def find_optimal_clusters(self, embeddings: np.ndarray, 
                            method: str = 'kmeans',
                            k_range: Tuple[int, int] = (2, 20)) -> Dict:
        """Find optimal number of clusters"""
        print(f"Finding optimal clusters using {method}...")
        
        cache_key = f"{method}_{k_range[0]}_{k_range[1]}"
        cache_file = get_output_path(f'clustering_analysis_{cache_key}.npz')
        
        if os.path.exists(cache_file):
            print(f"Loading cached clustering analysis from {cache_file}")
            data = np.load(cache_file, allow_pickle=True)
            return data['results'].item()
        
        results = {
            'k_values': [],
            'silhouette_scores': [],
            'calinski_scores': [],
            'davies_bouldin_scores': [],
            'labels': {},
            'best_k': None,
            'best_score': -1
        }
        
        for k in range(k_range[0], k_range[1] + 1):
            if method == 'kmeans':
                clusterer = KMeans(n_clusters=k, random_state=42, n_init=10)
            elif method == 'hdbscan':
                clusterer = hdbscan.HDBSCAN(min_cluster_size=max(2, len(embeddings)//k))
            else:
                raise ValueError(f"Unknown clustering method: {method}")
            
            labels = clusterer.fit_predict(embeddings)
            
            # Skip if only one cluster or too many noise points
            if len(np.unique(labels)) < 2:
                continue
                
            if method == 'hdbscan' and np.sum(labels == -1) > len(labels) * 0.5:
                continue
            
            # Calculate metrics
            sil_score = silhouette_score(embeddings, labels)
            cal_score = calinski_harabasz_score(embeddings, labels)
            db_score = davies_bouldin_score(embeddings, labels)
            
            results['k_values'].append(k)
            results['silhouette_scores'].append(sil_score)
            results['calinski_scores'].append(cal_score)
            results['davies_bouldin_scores'].append(db_score)
            results['labels'][k] = labels
            
            # Track best silhouette score
            if sil_score > results['best_score']:
                results['best_score'] = sil_score
                results['best_k'] = k
            
            print(f"  k={k}: Silhouette={sil_score:.3f}, Calinski={cal_score:.1f}, DB={db_score:.3f}")
        
        # Cache results
        ensure_directories()
        np.savez(cache_file, results=results)
        print(f"Saved clustering analysis to {cache_file}")
        
        return results

def load_dmnc_data() -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """Load the main dMNC dataset"""
    data_path = get_data_path()
    print(f"Loading dMNC data from {data_path}")
    
    data = np.load(data_path, allow_pickle=True)
    matrices = data['matrices']
    dates = pd.to_datetime(data['dates'])
    
    print(f"Loaded {len(matrices)} matrices with shape {matrices[0].shape}")
    print(f"Date range: {dates[0]} to {dates[-1]}")
    
    return matrices, dates

def save_analysis_results(results: Dict, filename: str):
    """Save analysis results"""
    ensure_directories()
    output_path = get_output_path(filename)
    
    # Convert any torch tensors to numpy
    processed_results = {}
    for key, value in results.items():
        if isinstance(value, torch.Tensor):
            processed_results[key] = value.detach().cpu().numpy()
        else:
            processed_results[key] = value
    
    np.savez(output_path, **processed_results)
    print(f"Saved results to {output_path}")

def load_analysis_results(filename: str) -> Optional[Dict]:
    """Load analysis results if they exist"""
    output_path = get_output_path(filename)
    
    if os.path.exists(output_path):
        print(f"Loading cached results from {output_path}")
        data = np.load(output_path, allow_pickle=True)
        return {key: data[key].item() if data[key].ndim == 0 else data[key] 
                for key in data.keys()}
    
    return None

if __name__ == "__main__":
    # Test the feature extraction
    ensure_directories()
    
    matrices, dates = load_dmnc_data()
    
    # Test feature extraction
    extractor = GraphFeatureExtractor()
    features, feature_names = extractor.extract_sequence_features(matrices[:100])  # Test on first 100
    
    print(f"Extracted features shape: {features.shape}")
    print(f"Feature names: {feature_names}")
    
    # Test embedding manager
    embedding_manager = GraphEmbeddingManager()
    embeddings = embedding_manager.load_or_create_embeddings('statistical', matrices[:100])
    
    print(f"Embeddings shape: {embeddings.shape}")
    print("Feature extraction module test completed!")
