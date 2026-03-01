"""
API Routes
"""
from .regression_routes import regression_bp
from .classification_routes import classification_bp
from .knn_routes import knn_bp
from .dimensionality_routes import dimensionality_bp
from .database_routes import database_bp
from .misc_routes import misc_bp
from .clustering_routes import clustering_bp

__all__ = [
    'regression_bp',
    'classification_bp',
    'knn_bp',
    'dimensionality_bp',
    'database_bp',
    'misc_bp',
    'clustering_bp'
]
