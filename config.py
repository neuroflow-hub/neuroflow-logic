"""
Flask application configuration
"""
from flask import Flask
from flask_cors import CORS

def create_app():
    """Create and configure Flask application"""
    app = Flask(__name__)
    CORS(app)
    
    # Register blueprints
    from routes.regression_routes import regression_bp
    from routes.classification_routes import classification_bp
    from routes.knn_routes import knn_bp
    from routes.dimensionality_routes import dimensionality_bp
    from routes.database_routes import database_bp
    from routes.misc_routes import misc_bp
    from routes.clustering_routes import clustering_bp
    from routes.neural_network_routes import neural_network_bp
    
    app.register_blueprint(regression_bp)
    app.register_blueprint(classification_bp)
    app.register_blueprint(knn_bp)
    app.register_blueprint(dimensionality_bp)
    app.register_blueprint(database_bp)
    app.register_blueprint(misc_bp)
    app.register_blueprint(clustering_bp)
    app.register_blueprint(neural_network_bp)
    
    return app

