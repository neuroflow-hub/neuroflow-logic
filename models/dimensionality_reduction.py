"""
Dimensionality Reduction Models
Corrected implementations of PCA and SVD
"""
import numpy as np


class PCA:
    """
    Principal Component Analysis implementation from scratch
    Supports both explicit component count and variance-based selection
    """
    
    def __init__(self, n_components=None, variance_threshold=None, standardize=True, center=True):
        """
        Initialize PCA
        
        Parameters:
        - n_components: Explicit number of components (1 to N)
        - variance_threshold: Variance retention threshold (0.0 to 1.0)
        - standardize: Whether to scale data to unit variance
        - center: Whether to center data (subtract mean)
        """
        self.n_components = n_components
        self.variance_threshold = variance_threshold
        self.standardize = standardize
        self.center = center
        
        # Fitted attributes
        self.mean_ = None
        self.std_ = None
        self.components_ = None  # Principal components (eigenvectors)
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.n_components_ = None  # Actual number of components used
        self.is_fitted = False
    
    def fit(self, X):
        """
        Fit PCA on data X
        
        Parameters:
        - X: Input data (n_samples, n_features)
        
        Returns:
        - self
        """
        X = np.array(X, dtype=float)
        
        # Handle 1D case
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        n_samples, n_features = X.shape
        
        # Validate n_components
        max_components = min(n_samples, n_features)
        if self.n_components is not None and self.n_components > max_components:
            raise ValueError(f"n_components={self.n_components} must be <= min(n_samples, n_features)={max_components}")
        
        # Standardize data if requested
        if self.center:
            self.mean_ = np.mean(X, axis=0)
        else:
            self.mean_ = np.zeros(n_features)
            
        if self.standardize:
            self.std_ = np.std(X, axis=0)
            # Handle constant features
            self.std_ = np.where(self.std_ < 1e-10, 1.0, self.std_)
        else:
            self.std_ = np.ones(n_features)
            
        # Apply preprocessing
        X_centered = (X - self.mean_) / self.std_
        
        # Compute covariance matrix
        # Use ddof=1 for unbiased estimator (sample covariance)
        cov_matrix = np.cov(X_centered.T, ddof=1)
        
        # Use eigh for symmetric matrices (more stable for real symmetric matrices)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        
        # Sort by eigenvalues in descending order
        idx = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Ensure eigenvalues are non-negative (numerical stability)
        eigenvalues = np.maximum(eigenvalues, 0)
        
        # Calculate explained variance
        total_variance = np.sum(eigenvalues)
        if total_variance < 1e-10:
            # All features are constant
            self.explained_variance_ratio_ = np.zeros(n_features)
        else:
            self.explained_variance_ratio_ = eigenvalues / total_variance
        
        self.explained_variance_ = eigenvalues
        
        # Determine number of components
        if self.variance_threshold is not None:
            # Validate variance threshold
            if not 0 < self.variance_threshold <= 1:
                raise ValueError("variance_threshold must be in (0, 1]")
            
            # Use variance threshold
            cumulative_variance = np.cumsum(self.explained_variance_ratio_)
            # Find where cumulative variance >= threshold
            idx_threshold = np.where(cumulative_variance >= self.variance_threshold)[0]
            if len(idx_threshold) > 0:
                self.n_components_ = idx_threshold[0] + 1
            else:
                # If threshold not met (due to numerical issues), use all components
                self.n_components_ = len(eigenvalues)
            
            # Ensure at least 1 component
            self.n_components_ = max(1, min(self.n_components_, max_components))
        elif self.n_components is not None:
            # Use explicit component count
            self.n_components_ = min(self.n_components, max_components)
            if self.n_components_ <= 0:
                raise ValueError("n_components must be >= 1")
        else:
            # Default: use all components
            self.n_components_ = max_components
        
        # Store principal components (eigenvectors)
        # Transpose to match sklearn convention: shape (n_components, n_features)
        self.components_ = eigenvectors[:, :self.n_components_].T
        
        # Update explained variance to match selected components
        self.explained_variance_ = self.explained_variance_[:self.n_components_]
        self.explained_variance_ratio_ = self.explained_variance_ratio_[:self.n_components_]
        
        self.is_fitted = True
        return self
    
    def transform(self, X):
        """
        Transform data using fitted PCA
        
        Parameters:
        - X: Input data (n_samples, n_features)
        
        Returns:
        - X_transformed: Transformed data (n_samples, n_components)
        """
        if not self.is_fitted:
            raise ValueError("PCA not fitted yet. Call fit() first.")
        
        X = np.array(X, dtype=float)
        
        # Handle 1D case
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Check dimensions match
        if X.shape[1] != len(self.mean_):
            raise ValueError(f"X has {X.shape[1]} features, but PCA was fitted with {len(self.mean_)} features")
        
        # Standardize using fitted parameters
        if self.standardize:
            X_centered = (X - self.mean_) / self.std_
        else:
            X_centered = X - self.mean_
        
        # Project onto principal components
        # components_ shape: (n_components, n_features)
        # So we need: X_centered @ components_.T
        X_transformed = X_centered @ self.components_.T
        
        return X_transformed
    
    def fit_transform(self, X):
        """
        Fit PCA and transform data in one step
        
        Parameters:
        - X: Input data (n_samples, n_features)
        
        Returns:
        - X_transformed: Transformed data (n_samples, n_components)
        """
        self.fit(X)
        return self.transform(X)
    
    def inverse_transform(self, X_transformed):
        """
        Transform data back to original space
        
        Parameters:
        - X_transformed: Transformed data (n_samples, n_components)
        
        Returns:
        - X_original: Data in original space (n_samples, n_features)
        """
        if not self.is_fitted:
            raise ValueError("PCA not fitted yet. Call fit() first.")
        
        # components_ shape: (n_components, n_features)
        # Reconstruct: X_transformed @ components_
        X_reconstructed = X_transformed @ self.components_
        
        # Add back mean and scale
        if self.standardize:
            X_reconstructed = X_reconstructed * self.std_ + self.mean_
        else:
            X_reconstructed = X_reconstructed + self.mean_
        
        return X_reconstructed
    
    def get_loadings(self):
        """
        Get component loadings (correlation between original features and PCs)
        
        Returns:
        - loadings: Component loadings matrix (n_features, n_components)
        """
        if not self.is_fitted:
            raise ValueError("PCA not fitted yet. Call fit() first.")
        
        # Loadings are the eigenvectors scaled by sqrt of eigenvalues
        # components_ shape: (n_components, n_features)
        # For loadings: (n_features, n_components)
        loadings = self.components_.T * np.sqrt(self.explained_variance_)
        return loadings
    
    def get_cumulative_variance(self):
        """
        Get cumulative explained variance ratio
        
        Returns:
        - cumulative_variance: Cumulative explained variance ratio for each component
        """
        if not self.is_fitted:
            raise ValueError("PCA not fitted yet. Call fit() first.")
        
        return np.cumsum(self.explained_variance_ratio_)


class SVD:
    """
    Singular Value Decomposition implementation using numpy
    Provides same interface as PCA for dimensionality reduction
    """
    
    def __init__(self, n_components=None, variance_threshold=None, standardize=True, center=True):
        """
        Initialize SVD
        
        Parameters:
        - n_components: Explicit number of components (1 to N)
        - variance_threshold: Variance retention threshold (0.0 to 1.0)
        - standardize: Whether to scale data to unit variance
        - center: Whether to center data (subtract mean)
        """
        self.n_components = n_components
        self.variance_threshold = variance_threshold
        self.standardize = standardize
        self.center = center
        
        # Fitted attributes
        self.mean_ = None
        self.std_ = None
        self.components_ = None  # Right singular vectors (eigenvectors)
        self.singular_values_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.n_components_ = None  # Actual number of components used
        self.is_fitted = False
        self.U_ = None  # Left singular vectors (optional storage)
    
    def fit(self, X):
        """
        Fit SVD on data X
        
        Parameters:
        - X: Input data (n_samples, n_features)
        
        Returns:
        - self
        """
        X = np.array(X, dtype=float)
        
        # Handle 1D case
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        n_samples, n_features = X.shape
        
        # Validate n_components
        max_components = min(n_samples, n_features)
        if self.n_components is not None and self.n_components > max_components:
            raise ValueError(f"n_components={self.n_components} must be <= min(n_samples, n_features)={max_components}")
        
        # Standardize data if requested
        if self.center:
            self.mean_ = np.mean(X, axis=0)
        else:
            self.mean_ = np.zeros(n_features)
            
        if self.standardize:
            self.std_ = np.std(X, axis=0)
            # Handle constant features
            self.std_ = np.where(self.std_ < 1e-10, 1.0, self.std_)
        else:
            self.std_ = np.ones(n_features)
            
        # Apply preprocessing
        X_centered = (X - self.mean_) / self.std_
        
        # Compute SVD
        # full_matrices=False gives economy-size SVD
        try:
            U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        except np.linalg.LinAlgError as e:
            raise ValueError(f"SVD computation failed: {e}")
        
        # Store singular values
        self.singular_values_ = S
        
        # Calculate explained variance (same as PCA when data is centered)
        # For centered data: eigenvalues = (singular_values^2) / (n_samples - 1)
        if n_samples > 1:
            self.explained_variance_ = (S ** 2) / (n_samples - 1)
        else:
            self.explained_variance_ = S ** 2
        
        total_variance = np.sum(self.explained_variance_)
        if total_variance < 1e-10:
            self.explained_variance_ratio_ = np.zeros_like(S)
        else:
            self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        
        # Determine number of components
        if self.variance_threshold is not None:
            # Validate variance threshold
            if not 0 < self.variance_threshold <= 1:
                raise ValueError("variance_threshold must be in (0, 1]")
            
            # Use variance threshold
            cumulative_variance = np.cumsum(self.explained_variance_ratio_)
            # Find where cumulative variance >= threshold
            idx_threshold = np.where(cumulative_variance >= self.variance_threshold)[0]
            if len(idx_threshold) > 0:
                self.n_components_ = idx_threshold[0] + 1
            else:
                # If threshold not met (due to numerical issues), use all components
                self.n_components_ = len(S)
            
            # Ensure at least 1 component
            self.n_components_ = max(1, min(self.n_components_, max_components))
        elif self.n_components is not None:
            # Use explicit component count
            self.n_components_ = min(self.n_components, max_components)
            if self.n_components_ <= 0:
                raise ValueError("n_components must be >= 1")
        else:
            # Default: use all components
            self.n_components_ = max_components
        
        # Store components (right singular vectors)
        # Vt shape: (n_components, n_features) where n_components = min(n_samples, n_features)
        # Transpose to match sklearn convention: shape (n_components, n_features)
        self.components_ = Vt[:self.n_components_]
        
        # Optionally store left singular vectors
        self.U_ = U[:, :self.n_components_]
        
        # Update explained variance to match selected components
        self.explained_variance_ = self.explained_variance_[:self.n_components_]
        self.explained_variance_ratio_ = self.explained_variance_ratio_[:self.n_components_]
        self.singular_values_ = self.singular_values_[:self.n_components_]
        
        self.is_fitted = True
        return self
    
    def transform(self, X):
        """
        Transform data using fitted SVD
        
        Parameters:
        - X: Input data (n_samples, n_features)
        
        Returns:
        - X_transformed: Transformed data (n_samples, n_components)
        """
        if not self.is_fitted:
            raise ValueError("SVD not fitted yet. Call fit() first.")
        
        X = np.array(X, dtype=float)
        
        # Handle 1D case
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Check dimensions match
        if X.shape[1] != len(self.mean_):
            raise ValueError(f"X has {X.shape[1]} features, but SVD was fitted with {len(self.mean_)} features")
        
        # Standardize using fitted parameters
        if self.standardize:
            X_centered = (X - self.mean_) / self.std_
        else:
            X_centered = X - self.mean_
        
        # Project onto principal components (right singular vectors)
        # components_ shape: (n_components, n_features)
        # So we need: X_centered @ components_.T
        X_transformed = X_centered @ self.components_.T
        
        return X_transformed
    
    def fit_transform(self, X):
        """
        Fit SVD and transform data in one step
        
        Parameters:
        - X: Input data (n_samples, n_features)
        
        Returns:
        - X_transformed: Transformed data (n_samples, n_components)
        """
        self.fit(X)
        
        # For fit_transform, we can compute transformation more efficiently
        # using stored left singular vectors and singular values
        if self.U_ is not None:
            # X_transformed = U * S
            X_transformed = self.U_ * self.singular_values_[np.newaxis, :]
            return X_transformed
        else:
            # Fall back to standard transform
            return self.transform(X)
    
    def inverse_transform(self, X_transformed):
        """
        Transform data back to original space
        
        Parameters:
        - X_transformed: Transformed data (n_samples, n_components)
        
        Returns:
        - X_original: Data in original space (n_samples, n_features)
        """
        if not self.is_fitted:
            raise ValueError("SVD not fitted yet. Call fit() first.")
        
        # components_ shape: (n_components, n_features)
        # Reconstruct: X_transformed @ components_
        X_reconstructed = X_transformed @ self.components_
        
        # Add back mean and scale
        if self.standardize:
            X_reconstructed = X_reconstructed * self.std_ + self.mean_
        else:
            X_reconstructed = X_reconstructed + self.mean_
        
        return X_reconstructed
    
    def get_loadings(self):
        """
        Get component loadings (scaled right singular vectors)
        
        Returns:
        - loadings: Component loadings matrix (n_features, n_components)
        """
        if not self.is_fitted:
            raise ValueError("SVD not fitted yet. Call fit() first.")
        
        # Loadings are the right singular vectors scaled by sqrt of explained variance
        # components_ shape: (n_components, n_features)
        # For loadings: (n_features, n_components)
        loadings = self.components_.T * np.sqrt(self.explained_variance_)
        return loadings
    
    def get_cumulative_variance(self):
        """
        Get cumulative explained variance ratio
        
        Returns:
        - cumulative_variance: Cumulative explained variance ratio for each component
        """
        if not self.is_fitted:
            raise ValueError("SVD not fitted yet. Call fit() first.")
        
        return np.cumsum(self.explained_variance_ratio_)


