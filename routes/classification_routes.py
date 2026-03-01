"""
Classification API Routes
"""
from flask import Blueprint, request, jsonify
import numpy as np
from models import LogisticRegression, GaussianNaiveBayes
from utils import (
    train_test_split,
    classification_metrics,
    safe_float_conversion
)

classification_bp = Blueprint('classification', __name__)


@classification_bp.route('/api/logistic-regression', methods=['POST'])
def api_logistic_regression():
    try:
        data = request.json
        X = np.array(data["X"], dtype=float)
        y = np.array(data["y"])

        train_percent = data.get("train_percent", 80)
        test_size = 1 - train_percent/100

        # Convert labels to 0/1 if not already
        unique_labels = np.unique(y)
        if len(unique_labels) != 2:
            return jsonify({"error": "Logistic regression requires binary labels"}), 400

        # Map smallest label → 0, largest → 1
        if not np.array_equal(unique_labels, [0, 1]):
            low = unique_labels.min()
            y = (y != low).astype(int)

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

        # Model (custom implementation)
        learning_rate = data.get("learning_rate", 0.1)
        n_iterations = data.get("n_iterations", 10000)
        
        model = LogisticRegression(
            C=data.get("C", 1.0),
            learning_rate=learning_rate,
            n_iterations=n_iterations
        )
        model.fit(X_train, y_train)

        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        y_test_proba = model.predict_proba(X_test)

        return jsonify({
            "success": True,
            "coefficients": safe_float_conversion(model.coef_),
            "intercept": float(model.intercept_),
            "train_metrics": classification_metrics(y_train, y_train_pred),
            "test_metrics": classification_metrics(y_test, y_test_pred),
            "train_predictions": safe_float_conversion(y_train_pred),
            "test_predictions": safe_float_conversion(y_test_pred),
            "test_probabilities": safe_float_conversion(y_test_proba),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "test_X": safe_float_conversion(X_test),
            "test_y_actual": safe_float_conversion(y_test)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@classification_bp.route("/api/naive-bayes", methods=["POST"])
def api_naive_bayes():
    """
    Naive Bayes Classification endpoint using custom implementation
    
    Request body:
    - X: Feature matrix (2D array)
    - y: Target labels (1D array)
    - train_percent: Percentage of data for training (default: 80)
    - alpha: Laplace smoothing parameter (default: 1.0)
    """
    try:
        data = request.json
        X = np.array(data["X"], dtype=float)
        y = np.array(data["y"])

        train_percent = data.get("train_percent", 80)
        alpha = data.get("alpha", 1.0)
        
        # Validate alpha
        if alpha < 0:
            return jsonify({"error": "Alpha (Laplace smoothing) must be non-negative"}), 400

        test_size = max(0.1, min(0.5, 1 - train_percent/100))

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

        # Use custom GaussianNaiveBayes implementation
        # var_smoothing parameter adds a small value to variances for stability
        # We'll use alpha * 1e-9 as var_smoothing to incorporate user's alpha
        model = GaussianNaiveBayes(var_smoothing=alpha * 1e-9)
        model.fit(X_train, y_train)

        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Get probabilities for test set
        y_test_proba = model.predict_proba(X_test)
        
        # For binary classification, return probability of positive class
        if len(model.classes_) == 2:
            # Probability of class 1 (positive class)
            test_probabilities = y_test_proba[:, 1]
        else:
            # For multi-class, return all probabilities
            test_probabilities = y_test_proba.tolist()
        
        # Extract class statistics for model evaluator
        class_means_dict = {}
        class_vars_dict = {}
        class_priors_dict = {}
        
        for idx, cls in enumerate(model.classes_):
            class_means_dict[int(cls)] = safe_float_conversion(model.theta_[idx])
            class_vars_dict[int(cls)] = safe_float_conversion(model.var_[idx])
            class_priors_dict[int(cls)] = float(model.class_prior_[idx])

        return jsonify({
            "success": True,
            "alpha": alpha,
            "classes": [int(c) for c in model.classes_],
            "class_means": class_means_dict,
            "class_vars": class_vars_dict,
            "class_priors": class_priors_dict,
            "train_metrics": classification_metrics(y_train, y_train_pred),
            "test_metrics": classification_metrics(y_test, y_test_pred),
            "train_predictions": safe_float_conversion(y_train_pred),
            "test_predictions": safe_float_conversion(y_test_pred),
            "test_probabilities": safe_float_conversion(test_probabilities),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "test_X": safe_float_conversion(X_test),
            "test_y_actual": safe_float_conversion(y_test)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
