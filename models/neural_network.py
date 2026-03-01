"""
Multi-Layer Perceptron (MLP) - Production-Grade Implementation
Educational feedforward neural network using only NumPy

Design Philosophy:
- Explicit forward/backward propagation (no autograd)
- Clear separation of concerns (activation, loss, optimization)
- Mathematically correct gradient computation
- Suitable for teaching and production use

Author: NeuroFlow Team
"""
import numpy as np


class MLP:
    """
    Multi-Layer Perceptron (Feedforward Neural Network)
    
    A fully connected neural network with configurable architecture,
    supporting regression and classification tasks.
    
    Architecture:
        Input → Hidden Layers → Output
        
    Parameters
    ----------
    hidden_layers : list of int
        Number of neurons in each hidden layer. Example: [64, 32]
    activation : str, default='relu'
        Activation function for hidden layers: 'relu', 'tanh', 'sigmoid'
    optimizer : str, default='adam'
        Optimization algorithm: 'adam', 'sgd'
    learning_rate : float, default=0.001
        Step size for gradient descent
    epochs : int, default=100
        Number of complete passes through training data
    batch_size : int, default=32
        Number of samples per gradient update
    task_type : str, default='regression'
        'regression', 'binary_classification', 'multiclass_classification'
    early_stopping : bool, default=False
        Whether to use early stopping during training
    patience : int, default=10
        Number of epochs with no improvement before stopping
    min_delta : float, default=0.0001
        Minimum change in validation loss to qualify as improvement
    validation_split : float, default=0.2
        Fraction of training data to use for validation (0.0 to 1.0)
    random_state : int, default=42
        Seed for reproducibility
        
    Attributes
    ----------
    weights : list of ndarray
        Weight matrices for each layer
    biases : list of ndarray
        Bias vectors for each layer
    loss_history : list
        Training loss at each epoch
    accuracy_history : list
        Training accuracy at each epoch (classification only)
    val_loss_history : list
        Validation loss at each epoch (if early_stopping=True)
    val_accuracy_history : list
        Validation accuracy at each epoch (if early_stopping=True and classification)
    best_weights : list of ndarray
        Best weights found during training (if early_stopping=True)
    best_biases : list of ndarray
        Best biases found during training (if early_stopping=True)
    best_val_loss : float
        Best validation loss achieved (if early_stopping=True)
    best_epoch : int
        Epoch where best validation loss was achieved (if early_stopping=True)
    stopped_epoch : int
        Epoch where training stopped (if early_stopping=True and triggered)
    classes_ : ndarray
        Unique class labels (classification only)
    n_classes_ : int
        Number of classes (classification only)
    """
    
    def __init__(
        self,
        hidden_layers=[64, 32],
        activation='relu',
        optimizer='adam',
        learning_rate=0.001,
        epochs=100,
        batch_size=32,
        task_type='regression',
        early_stopping=False,
        patience=10,
        min_delta=0.0001,
        validation_split=0.2,
        random_state=42
    ):
        # Network architecture
        self.hidden_layers = hidden_layers
        self.activation = activation.lower()
        self.task_type = task_type.lower()
        
        # Training hyperparameters
        self.optimizer = optimizer.lower()
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        
        # Early stopping configuration
        self.early_stopping = early_stopping
        self.patience = patience
        self.min_delta = min_delta
        self.validation_split = validation_split
        
        # Network parameters (initialized during fit)
        self.weights = []
        self.biases = []
        
        # Adam optimizer state
        self.m_weights = []  # First moment (mean)
        self.v_weights = []  # Second moment (variance)
        self.m_biases = []
        self.v_biases = []
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.t = 0  # Time step
        
        # Training history
        self.loss_history = []
        self.accuracy_history = []
        self.val_loss_history = []
        self.val_accuracy_history = []
        
        # Early stopping state
        self.best_weights = None
        self.best_biases = None
        self.best_val_loss = np.inf
        self.best_epoch = 0
        self.stopped_epoch = 0
        
        # Classification metadata
        self.classes_ = None
        self.n_classes_ = None
        
        # Set random seed
        np.random.seed(random_state)
        
        # Validate configuration
        self._validate_config()
    
    def _validate_config(self):
        """Validate hyperparameter configuration"""
        valid_activations = ['relu', 'tanh', 'sigmoid']
        if self.activation not in valid_activations:
            raise ValueError(f"activation must be one of {valid_activations}")
        
        valid_optimizers = ['adam', 'sgd']
        if self.optimizer not in valid_optimizers:
            raise ValueError(f"optimizer must be one of {valid_optimizers}")
        
        valid_tasks = ['regression', 'binary_classification', 'multiclass_classification']
        if self.task_type not in valid_tasks:
            raise ValueError(f"task_type must be one of {valid_tasks}")
        
        if len(self.hidden_layers) == 0:
            raise ValueError("At least one hidden layer is required")
        
        if any(n <= 0 for n in self.hidden_layers):
            raise ValueError("All hidden layers must have at least 1 neuron")
    
    # ========================================================================
    # ACTIVATION FUNCTIONS
    # ========================================================================
    
    def _relu(self, z):
        """
        Rectified Linear Unit: f(z) = max(0, z)
        
        Advantages: No vanishing gradient for z > 0, computationally efficient
        """
        return np.maximum(0, z)
    
    def _relu_derivative(self, z):
        """
        ReLU derivative: f'(z) = 1 if z > 0 else 0
        
        Note: Derivative at z=0 is technically undefined, we use 0
        """
        return (z > 0).astype(float)
    
    def _tanh(self, z):
        """
        Hyperbolic tangent: f(z) = (e^z - e^-z) / (e^z + e^-z)
        
        Output range: (-1, 1)
        Zero-centered, which can help with convergence
        """
        return np.tanh(z)
    
    def _tanh_derivative(self, z):
        """
        Tanh derivative: f'(z) = 1 - tanh²(z)
        
        Derived using quotient rule on tanh definition
        """
        tanh_z = np.tanh(z)
        return 1 - tanh_z ** 2
    
    def _sigmoid(self, z):
        """
        Logistic sigmoid: f(z) = 1 / (1 + e^-z)
        
        Output range: (0, 1)
        Used for binary classification output
        
        Numerical stability: Clip z to prevent overflow
        """
        z_clipped = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z_clipped))
    
    def _sigmoid_derivative(self, z):
        """
        Sigmoid derivative: f'(z) = sigmoid(z) * (1 - sigmoid(z))
        
        Derived using chain rule on sigmoid definition
        """
        sig = self._sigmoid(z)
        return sig * (1 - sig)
    
    def _softmax(self, z):
        """
        Softmax activation: f(z_i) = e^z_i / Σ(e^z_j)
        
        Converts logits to probability distribution
        Output: Each row sums to 1
        
        Numerical stability: Subtract max(z) before exp to prevent overflow
        This doesn't change the result due to softmax's translation invariance
        """
        # Subtract max for numerical stability
        z_shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def _apply_activation(self, z):
        """Apply configured activation function to hidden layers"""
        if self.activation == 'relu':
            return self._relu(z)
        elif self.activation == 'tanh':
            return self._tanh(z)
        elif self.activation == 'sigmoid':
            return self._sigmoid(z)
        else:
            raise ValueError(f"Unknown activation: {self.activation}")
    
    def _apply_activation_derivative(self, z):
        """Compute derivative of configured activation function"""
        if self.activation == 'relu':
            return self._relu_derivative(z)
        elif self.activation == 'tanh':
            return self._tanh_derivative(z)
        elif self.activation == 'sigmoid':
            return self._sigmoid_derivative(z)
        else:
            raise ValueError(f"Unknown activation: {self.activation}")
    
    # ========================================================================
    # WEIGHT INITIALIZATION
    # ========================================================================
    
    def _initialize_weights(self, input_dim, output_dim):
        """
        Initialize network weights using appropriate strategy
        
        He initialization (ReLU): std = sqrt(2 / n_in)
        Xavier initialization (tanh/sigmoid): std = sqrt(1 / n_in)
        
        Rationale:
        - He init accounts for ReLU's half-dead neurons
        - Xavier init maintains variance across layers for symmetric activations
        
        Parameters
        ----------
        input_dim : int
            Number of input features
        output_dim : int
            Number of output units (depends on task)
        """
        # Build layer dimensions: [input, hidden..., output]
        layer_dims = [input_dim] + self.hidden_layers + [output_dim]
        
        self.weights = []
        self.biases = []
        
        for i in range(len(layer_dims) - 1):
            n_in = layer_dims[i]
            n_out = layer_dims[i + 1]
            
            # Choose initialization strategy based on activation
            if self.activation == 'relu':
                # He initialization: optimized for ReLU
                std = np.sqrt(2.0 / n_in)
            else:
                # Xavier/Glorot initialization: for tanh/sigmoid
                std = np.sqrt(1.0 / n_in)
            
            # Initialize weights from normal distribution
            W = np.random.randn(n_in, n_out) * std
            
            # Initialize biases to zero (common practice)
            b = np.zeros((1, n_out))
            
            self.weights.append(W)
            self.biases.append(b)
        
        # Initialize Adam optimizer state if needed
        if self.optimizer == 'adam':
            self.m_weights = [np.zeros_like(W) for W in self.weights]
            self.v_weights = [np.zeros_like(W) for W in self.weights]
            self.m_biases = [np.zeros_like(b) for b in self.biases]
            self.v_biases = [np.zeros_like(b) for b in self.biases]
            self.t = 0
    
    # ========================================================================
    # FORWARD PROPAGATION
    # ========================================================================
    
    def _forward_pass(self, X):
        """
        Forward propagation through the network
        
        Computation flow:
        1. For each layer l:
           z^l = a^(l-1) @ W^l + b^l    (weighted sum)
           a^l = activation(z^l)         (activation)
        
        2. Output layer uses task-specific activation:
           - Regression: linear (no activation)
           - Binary classification: sigmoid
           - Multiclass classification: softmax
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input data
            
        Returns
        -------
        activations : list of ndarray
            Activations at each layer (including input)
        z_values : list of ndarray
            Pre-activation values at each layer
            
        Note: We store z_values for backpropagation
        """
        activations = [X]  # a^0 = X
        z_values = []
        
        n_layers = len(self.weights)
        
        for i in range(n_layers):
            # Compute weighted sum: z = a @ W + b
            z = np.dot(activations[-1], self.weights[i]) + self.biases[i]
            z_values.append(z)
            
            # Apply activation function
            if i == n_layers - 1:  # Output layer
                if self.task_type == 'multiclass_classification':
                    a = self._softmax(z)
                elif self.task_type == 'binary_classification':
                    a = self._sigmoid(z)
                else:  # regression
                    a = z  # Linear activation
            else:  # Hidden layers
                a = self._apply_activation(z)
            
            activations.append(a)
        
        return activations, z_values
    
    # ========================================================================
    # LOSS FUNCTIONS
    # ========================================================================
    
    def _compute_loss(self, y_true, y_pred):
        """
        Compute loss based on task type
        
        Regression: MSE = (1/n) Σ(y_true - y_pred)²
        Binary classification: BCE = -(1/n) Σ[y*log(p) + (1-y)*log(1-p)]
        Multiclass: CCE = -(1/n) Σ Σ y_true * log(y_pred)
        
        Parameters
        ----------
        y_true : ndarray
            True labels (one-hot for multiclass)
        y_pred : ndarray
            Predicted values/probabilities
            
        Returns
        -------
        loss : float
            Scalar loss value
        """
        n_samples = y_true.shape[0]
        
        if self.task_type == 'regression':
            # Mean Squared Error
            return np.mean((y_true - y_pred.flatten()) ** 2)
        
        elif self.task_type == 'binary_classification':
            # Binary Cross-Entropy
            # Clip predictions to prevent log(0)
            y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)
            return -np.mean(
                y_true * np.log(y_pred_clipped) + 
                (1 - y_true) * np.log(1 - y_pred_clipped)
            )
        
        else:  # multiclass_classification
            # Categorical Cross-Entropy
            # Clip predictions to prevent log(0)
            y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)
            return -np.mean(np.sum(y_true * np.log(y_pred_clipped), axis=1))
    
    # ========================================================================
    # BACKWARD PROPAGATION
    # ========================================================================
    
    def _backward_pass(self, X, y, activations, z_values):
        """
        Backward propagation using chain rule
        
        Mathematical foundation:
        -------------------------
        For layer l, we compute:
        
        δ^l = ∂L/∂z^l  (error term)
        
        Gradients:
        ∂L/∂W^l = (a^(l-1))^T @ δ^l / m
        ∂L/∂b^l = sum(δ^l) / m
        
        Error propagation:
        δ^(l-1) = δ^l @ (W^l)^T ⊙ f'(z^(l-1))
        
        Output layer special cases:
        ---------------------------
        Softmax + CCE: δ^L = y_pred - y_true
        Sigmoid + BCE: δ^L = y_pred - y_true
        Linear + MSE: δ^L = y_pred - y_true
        
        These simplifications come from cancellation in the chain rule
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input batch
        y : ndarray
            True labels (one-hot for multiclass)
        activations : list of ndarray
            Forward pass activations
        z_values : list of ndarray
            Forward pass pre-activations
            
        Returns
        -------
        gradients_w : list of ndarray
            Weight gradients for each layer
        gradients_b : list of ndarray
            Bias gradients for each layer
        """
        m = X.shape[0]  # Batch size
        n_layers = len(self.weights)
        
        gradients_w = []
        gradients_b = []
        
        # ====================================================================
        # OUTPUT LAYER GRADIENT
        # ====================================================================
        
        # For all our loss/activation combinations, the gradient simplifies to:
        # δ^L = y_pred - y_true
        #
        # This is NOT a coincidence - it's a mathematical property of
        # matching the activation to the loss function
        
        if self.task_type == 'multiclass_classification':
            # Softmax + Categorical Cross-Entropy
            delta = activations[-1] - y
        elif self.task_type == 'binary_classification':
            # Sigmoid + Binary Cross-Entropy
            delta = activations[-1] - y.reshape(-1, 1)
        else:  # regression
            # Linear + MSE
            delta = activations[-1] - y.reshape(-1, 1)
        
        # ====================================================================
        # BACKPROPAGATE THROUGH ALL LAYERS
        # ====================================================================
        
        for i in range(n_layers - 1, -1, -1):
            # Compute gradients for current layer
            grad_w = np.dot(activations[i].T, delta) / m
            grad_b = np.sum(delta, axis=0, keepdims=True) / m
            
            # Store gradients (we'll reverse the list at the end)
            gradients_w.insert(0, grad_w)
            gradients_b.insert(0, grad_b)
            
            # Propagate error to previous layer (if not at input)
            if i > 0:
                # δ^(l-1) = δ^l @ (W^l)^T ⊙ f'(z^(l-1))
                delta = np.dot(delta, self.weights[i].T) * \
                        self._apply_activation_derivative(z_values[i - 1])
        
        return gradients_w, gradients_b
    
    # ========================================================================
    # OPTIMIZATION
    # ========================================================================
    
    def _update_weights_sgd(self, gradients_w, gradients_b):
        """
        Stochastic Gradient Descent update
        
        Update rule:
        W := W - η * ∂L/∂W
        b := b - η * ∂L/∂b
        
        Where η is the learning rate
        """
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * gradients_w[i]
            self.biases[i] -= self.learning_rate * gradients_b[i]
    
    def _update_weights_adam(self, gradients_w, gradients_b):
        """
        Adam (Adaptive Moment Estimation) optimizer
        
        Algorithm:
        ----------
        1. Update biased first moment estimate:
           m_t = β₁ * m_(t-1) + (1 - β₁) * g_t
           
        2. Update biased second moment estimate:
           v_t = β₂ * v_(t-1) + (1 - β₂) * g_t²
           
        3. Compute bias-corrected estimates:
           m̂_t = m_t / (1 - β₁^t)
           v̂_t = v_t / (1 - β₂^t)
           
        4. Update parameters:
           θ_t = θ_(t-1) - η * m̂_t / (√v̂_t + ε)
        
        Hyperparameters:
        ----------------
        β₁ = 0.9   (exponential decay rate for first moment)
        β₂ = 0.999 (exponential decay rate for second moment)
        ε = 1e-8   (numerical stability constant)
        
        Advantages:
        -----------
        - Adaptive learning rates per parameter
        - Works well with sparse gradients
        - Requires little hyperparameter tuning
        """
        self.t += 1  # Increment time step
        
        for i in range(len(self.weights)):
            # ================================================================
            # UPDATE WEIGHTS
            # ================================================================
            
            # Update biased first moment (mean)
            self.m_weights[i] = self.beta1 * self.m_weights[i] + \
                               (1 - self.beta1) * gradients_w[i]
            
            # Update biased second moment (variance)
            self.v_weights[i] = self.beta2 * self.v_weights[i] + \
                               (1 - self.beta2) * (gradients_w[i] ** 2)
            
            # Compute bias-corrected estimates
            m_hat = self.m_weights[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v_weights[i] / (1 - self.beta2 ** self.t)
            
            # Update weights
            self.weights[i] -= self.learning_rate * m_hat / \
                              (np.sqrt(v_hat) + self.epsilon)
            
            # ================================================================
            # UPDATE BIASES
            # ================================================================
            
            # Update biased first moment (mean)
            self.m_biases[i] = self.beta1 * self.m_biases[i] + \
                              (1 - self.beta1) * gradients_b[i]
            
            # Update biased second moment (variance)
            self.v_biases[i] = self.beta2 * self.v_biases[i] + \
                              (1 - self.beta2) * (gradients_b[i] ** 2)
            
            # Compute bias-corrected estimates
            m_hat = self.m_biases[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v_biases[i] / (1 - self.beta2 ** self.t)
            
            # Update biases
            self.biases[i] -= self.learning_rate * m_hat / \
                             (np.sqrt(v_hat) + self.epsilon)
    
    def _update_weights(self, gradients_w, gradients_b):
        """Dispatch to appropriate optimizer"""
        if self.optimizer == 'sgd':
            self._update_weights_sgd(gradients_w, gradients_b)
        elif self.optimizer == 'adam':
            self._update_weights_adam(gradients_w, gradients_b)
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer}")
    
    # ========================================================================
    # TRAINING
    # ========================================================================
    
    def fit(self, X, y):
        """
        Train the neural network
        
        Training procedure:
        -------------------
        1. Preprocess labels (encode for classification)
        2. Split into train/validation if early stopping enabled
        3. Initialize weights
        4. For each epoch:
           a. Shuffle training data
           b. For each mini-batch:
              - Forward pass
              - Backward pass
              - Update weights
           c. Compute epoch metrics (train and validation)
           d. Check early stopping condition
        5. Restore best weights if early stopping was used
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data
        y : ndarray of shape (n_samples,)
            Target values
            
        Returns
        -------
        self : MLP
            Fitted estimator
        """
        X = np.array(X, dtype=float)
        y = np.array(y)
        
        n_samples, n_features = X.shape
        
        # ====================================================================
        # LABEL PREPROCESSING
        # ====================================================================
        
        if 'classification' in self.task_type:
            # Store unique classes
            self.classes_ = np.unique(y)
            self.n_classes_ = len(self.classes_)
            
            if self.task_type == 'binary_classification':
                # Map to {0, 1}
                y_encoded = (y == self.classes_[1]).astype(float)
                output_dim = 1
            else:  # multiclass
                # One-hot encoding
                y_encoded = np.zeros((n_samples, self.n_classes_))
                for i, cls in enumerate(self.classes_):
                    y_encoded[y == cls, i] = 1
                output_dim = self.n_classes_
        else:  # regression
            y_encoded = y.astype(float)
            output_dim = 1
        
        # ====================================================================
        # TRAIN/VALIDATION SPLIT (if early stopping enabled)
        # ====================================================================
        
        if self.early_stopping and self.validation_split > 0:
            # Shuffle indices
            indices = np.random.permutation(n_samples)
            
            # Calculate split point
            val_size = int(n_samples * self.validation_split)
            train_size = n_samples - val_size
            
            # Split data
            train_indices = indices[:train_size]
            val_indices = indices[train_size:]
            
            X_train = X[train_indices]
            y_train_encoded = y_encoded[train_indices]
            y_train_original = y[train_indices]
            
            X_val = X[val_indices]
            y_val_encoded = y_encoded[val_indices]
            y_val_original = y[val_indices]
            
            n_train_samples = train_size
        else:
            # Use all data for training
            X_train = X
            y_train_encoded = y_encoded
            y_train_original = y
            n_train_samples = n_samples
            
            X_val = None
            y_val_encoded = None
            y_val_original = None
        
        # ====================================================================
        # WEIGHT INITIALIZATION
        # ====================================================================
        
        self._initialize_weights(n_features, output_dim)
        
        # ====================================================================
        # EARLY STOPPING INITIALIZATION
        # ====================================================================
        
        if self.early_stopping:
            self.best_val_loss = np.inf
            self.best_epoch = 0
            self.stopped_epoch = 0
            patience_counter = 0
        
        # ====================================================================
        # TRAINING LOOP
        # ====================================================================
        
        for epoch in range(self.epochs):
            # Shuffle training data for this epoch
            indices = np.random.permutation(n_train_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train_encoded[indices]
            
            # Mini-batch training
            for i in range(0, n_train_samples, self.batch_size):
                # Extract mini-batch
                X_batch = X_shuffled[i:i + self.batch_size]
                y_batch = y_shuffled[i:i + self.batch_size]
                
                # Forward pass
                activations, z_values = self._forward_pass(X_batch)
                
                # Backward pass
                gradients_w, gradients_b = self._backward_pass(
                    X_batch, y_batch, activations, z_values
                )
                
                # Update weights
                self._update_weights(gradients_w, gradients_b)
            
            # ================================================================
            # EPOCH METRICS - TRAINING SET
            # ================================================================
            
            # Compute loss on training set
            activations_train, _ = self._forward_pass(X_train)
            train_loss = self._compute_loss(y_train_encoded, activations_train[-1])
            self.loss_history.append(float(train_loss))
            
            # Compute accuracy for classification
            if 'classification' in self.task_type:
                y_train_pred = self.predict(X_train)
                train_accuracy = np.mean(y_train_pred == y_train_original)
                self.accuracy_history.append(float(train_accuracy))
            
            # ================================================================
            # EPOCH METRICS - VALIDATION SET (if early stopping enabled)
            # ================================================================
            
            if self.early_stopping and X_val is not None:
                # Compute validation loss
                activations_val, _ = self._forward_pass(X_val)
                val_loss = self._compute_loss(y_val_encoded, activations_val[-1])
                self.val_loss_history.append(float(val_loss))
                
                # Compute validation accuracy for classification
                if 'classification' in self.task_type:
                    y_val_pred = self.predict(X_val)
                    val_accuracy = np.mean(y_val_pred == y_val_original)
                    self.val_accuracy_history.append(float(val_accuracy))
                
                # ============================================================
                # EARLY STOPPING CHECK
                # ============================================================
                
                # Check if validation loss improved
                if val_loss < self.best_val_loss - self.min_delta:
                    # Improvement found
                    self.best_val_loss = val_loss
                    self.best_epoch = epoch
                    patience_counter = 0
                    
                    # Save best weights (deep copy)
                    import copy
                    self.best_weights = copy.deepcopy(self.weights)
                    self.best_biases = copy.deepcopy(self.biases)
                else:
                    # No improvement
                    patience_counter += 1
                    
                    # Check if patience exceeded
                    if patience_counter >= self.patience:
                        self.stopped_epoch = epoch
                        break  # Stop training
        
        # ====================================================================
        # RESTORE BEST WEIGHTS (if early stopping was used and triggered)
        # ====================================================================
        
        if self.early_stopping and self.best_weights is not None:
            self.weights = self.best_weights
            self.biases = self.best_biases
        
        return self
    
    # ========================================================================
    # PREDICTION
    # ========================================================================
    
    def predict(self, X):
        """
        Make predictions on new data
        
        Regression: Returns continuous values
        Classification: Returns class labels
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input data
            
        Returns
        -------
        predictions : ndarray of shape (n_samples,)
            Predicted values or class labels
        """
        X = np.array(X, dtype=float)
        activations, _ = self._forward_pass(X)
        output = activations[-1]
        
        if self.task_type == 'regression':
            return output.flatten()
        
        elif self.task_type == 'binary_classification':
            # Threshold at 0.5
            binary_pred = (output.flatten() > 0.5).astype(int)
            # Map back to original class labels
            return self.classes_[binary_pred]
        
        else:  # multiclass_classification
            # Argmax to get predicted class index
            class_indices = np.argmax(output, axis=1)
            # Map back to original class labels
            return self.classes_[class_indices]
    
    def predict_proba(self, X):
        """
        Predict class probabilities (classification only)
        
        Binary: Returns [P(class=0), P(class=1)]
        Multiclass: Returns probability for each class
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input data
            
        Returns
        -------
        probabilities : ndarray
            Class probabilities
            
        Raises
        ------
        ValueError
            If called on regression task
        """
        if 'classification' not in self.task_type:
            raise ValueError("predict_proba only available for classification")
        
        X = np.array(X, dtype=float)
        activations, _ = self._forward_pass(X)
        output = activations[-1]
        
        if self.task_type == 'binary_classification':
            # Return probabilities for both classes
            proba = output.flatten()
            return np.column_stack([1 - proba, proba])
        else:  # multiclass
            return output
