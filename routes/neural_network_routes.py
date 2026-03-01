"""
Neural Network API Routes
Endpoints for training and evaluating Multi-Layer Perceptron models
"""
from flask import Blueprint, request, jsonify
import numpy as np
from models import MLP
from utils import (
    train_test_split,
    classification_metrics,
    regression_metrics,
    safe_float_conversion
)

neural_network_bp = Blueprint('neural_network', __name__)


@neural_network_bp.route('/api/mlp', methods=['POST'])
def api_mlp():
    """
    Multi-Layer Perceptron (MLP) training endpoint
    
    Request Body
    ------------
    X : list of list
        Feature matrix (n_samples × n_features)
    y : list
        Target values (n_samples,)
    train_percent : float, default=80
        Percentage of data for training
    task_type : str
        'regression', 'binary_classification', or 'multiclass_classification'
    hidden_layers : list of int
        Neurons per hidden layer, e.g., [64, 32]
    activation : str, default='relu'
        Hidden layer activation: 'relu', 'tanh', 'sigmoid'
    optimizer : str, default='adam'
        Optimization algorithm: 'adam', 'sgd'
    learning_rate : float, default=0.001
        Learning rate for gradient descent
    epochs : int, default=100
        Number of training epochs
    batch_size : int, default=32
        Mini-batch size
    feature_names : list of str, optional
        Names of input features
    target_name : str, optional
        Name of target variable
        
    Returns
    -------
    JSON response containing:
        - success : bool
        - task_type : str
        - architecture : dict
            Network configuration details
        - loss_history : list
            Training loss at each epoch
        - train_predictions : list
            Predictions on training set
        - test_predictions : list
            Predictions on test set
        - train_metrics : dict
            Training set performance metrics
        - test_metrics : dict
            Test set performance metrics
        - train_size : int
        - test_size : int
        - weights : list (classification only)
            Network weights for model evaluator
        - biases : list (classification only)
            Network biases for model evaluator
        - classes : list (classification only)
            Unique class labels
        - accuracy_history : list (classification only)
            Training accuracy at each epoch
    """
    try:
        # ====================================================================
        # PARSE REQUEST
        # ====================================================================
        
        data = request.json
        X = np.array(data["X"], dtype=float)
        y = np.array(data["y"])
        
        # Extract hyperparameters with defaults
        train_percent = data.get("train_percent", 80)
        task_type = data.get("task_type", "regression")
        hidden_layers = data.get("hidden_layers", [64, 32])
        activation = data.get("activation", "relu")
        optimizer = data.get("optimizer", "adam")
        learning_rate = data.get("learning_rate", 0.001)
        epochs = data.get("epochs", 100)
        batch_size = data.get("batch_size", 32)
        early_stopping = data.get("early_stopping", False)
        patience = data.get("patience", 10)
        min_delta = data.get("min_delta", 0.0001)
        validation_split = data.get("validation_split", 0.2)
        feature_names = data.get("feature_names", [])
        target_name = data.get("target_name", "target")
        
        # ====================================================================
        # VALIDATE INPUTS
        # ====================================================================
        
        if not hidden_layers or len(hidden_layers) == 0:
            return jsonify({
                "error": "At least one hidden layer is required"
            }), 400
        
        if any(n <= 0 for n in hidden_layers):
            return jsonify({
                "error": "All hidden layer sizes must be positive"
            }), 400
        
        if X.shape[0] < 2:
            return jsonify({
                "error": "At least 2 samples required for training"
            }), 400
        
        # ====================================================================
        # TASK TYPE INFERENCE
        # ====================================================================
        
        # ====================================================================
        # TASK TYPE VALIDATION & INFERENCE
        # ====================================================================
        
        unique_labels = np.unique(y)
        num_classes = len(unique_labels)

        # Validate Binary Classification constraint
        if task_type == "binary_classification":
            if num_classes > 2:
                return jsonify({
                    "error": f"Binary classification selected, but target '{target_name}' has {num_classes} unique classes. Please select Multiclass Classification."
                }), 400
        
        # Auto-detect classification subtype if needed
        if task_type == "classification":
            if num_classes <= 2:
                task_type = "binary_classification"
            else:
                task_type = "multiclass_classification"
        
        # ====================================================================
        # TRAIN/TEST SPLIT
        # ====================================================================
        
        test_size = 1 - train_percent / 100
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # ====================================================================
        # MODEL TRAINING
        # ====================================================================
        
        model = MLP(
            hidden_layers=hidden_layers,
            activation=activation,
            optimizer=optimizer,
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
            task_type=task_type,
            early_stopping=early_stopping,
            patience=patience,
            min_delta=min_delta,
            validation_split=validation_split,
            random_state=42
        )
        
        # Train the model
        model.fit(X_train, y_train)
        
        # ====================================================================
        # PREDICTIONS
        # ====================================================================
        
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # ====================================================================
        # BUILD RESPONSE
        # ====================================================================
        
        response_data = {
            "success": True,
            "task_type": task_type,
            "architecture": {
                "input_dim": X.shape[1],
                "hidden_layers": hidden_layers,
                "output_dim": (
                    1 if task_type in ["regression", "binary_classification"]
                    else len(model.classes_)
                ),
                "activation": activation,
                "optimizer": optimizer,
                "learning_rate": learning_rate,
                "epochs": epochs,
                "batch_size": batch_size,
                "early_stopping": early_stopping,
                "patience": patience,
                "min_delta": min_delta,
                "validation_split": validation_split
            },
            "loss_history": safe_float_conversion(model.loss_history),
            "train_predictions": safe_float_conversion(y_train_pred),
            "test_predictions": safe_float_conversion(y_test_pred),
            "test_X": safe_float_conversion(X_test.tolist()),  # Input features for test set
            "test_y_actual": safe_float_conversion(y_test.tolist()),  # Actual target values
            "train_size": len(X_train),
            "test_size": len(X_test),
            "feature_names": feature_names,
            "target_name": target_name
        }
        
        # Add early stopping data if enabled
        if early_stopping:
            response_data["val_loss_history"] = safe_float_conversion(model.val_loss_history)
            response_data["best_val_loss"] = float(model.best_val_loss)
            response_data["best_epoch"] = int(model.best_epoch)
            response_data["stopped_epoch"] = int(model.stopped_epoch)
            
            if 'classification' in task_type:
                response_data["val_accuracy_history"] = safe_float_conversion(model.val_accuracy_history)
        
        # ====================================================================
        # TASK-SPECIFIC METRICS
        # ====================================================================
        
        if task_type == "regression":
            # Regression metrics
            response_data["train_metrics"] = regression_metrics(
                y_train, y_train_pred
            )
            response_data["test_metrics"] = regression_metrics(
                y_test, y_test_pred
            )
            
        else:  # Classification
            # Classification metrics
            response_data["train_metrics"] = classification_metrics(
                y_train, y_train_pred
            )
            response_data["test_metrics"] = classification_metrics(
                y_test, y_test_pred
            )
            
            # Additional classification data
            response_data["classes"] = [
                int(c) if isinstance(c, (np.integer, int)) else float(c)
                for c in model.classes_
            ]
            response_data["accuracy_history"] = safe_float_conversion(
                model.accuracy_history
            )
            
            # Get class probabilities for test set
            y_test_proba = model.predict_proba(X_test)
            response_data["test_probabilities"] = safe_float_conversion(
                y_test_proba
            )
            
            # Store model weights/biases for Model Evaluator
            # (needed for client-side predictions)
            response_data["weights"] = [
                safe_float_conversion(w) for w in model.weights
            ]
            response_data["biases"] = [
                safe_float_conversion(b) for b in model.biases
            ]

        # Store model weights/biases for Model Evaluator and Visualizer
        # (needed for client-side predictions and structure visualization)
        response_data["weights"] = [
            safe_float_conversion(w) for w in model.weights
        ]
        response_data["biases"] = [
            safe_float_conversion(b) for b in model.biases
        ]
        
        return jsonify(response_data)
    
    except ValueError as e:
        # Validation errors (e.g., invalid hyperparameters)
        return jsonify({"error": str(e)}), 400
    
    except Exception as e:
        # Unexpected errors
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Training failed: {str(e)}"}), 500
