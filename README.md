# Neuroflow Logic (`neuroflow-logic`)

The computational engine and API service for the Neuroflow IDE. This component handles algorithm execution, data transformation, and model persistence.

## 🧠 Core Capabilities

- **ML Algorithms**: Implementations of Regression, Classification, Clustering, and Dimensionality Reduction.
- **Preprocessing**: Robust data cleaning, encoding, and normalization utilities.
- **Application Factory**: Scalable Flask architecture with modular blueprints.
- **High Performance**: Pure NumPy implementations for transparent "White Box" machine learning.

## 🛠️ Technology Stack

- **Language**: Python 3.9+
- **Framework**: Flask
- **Data Science**: NumPy, Pandas, Scikit-learn (used primarily for utilities and verification).
- **Environment Management**: `uv` (modern Python package manager).

## 📦 Getting Started

### Prerequisites

- **Python 3.9+**
- **uv** (recommended): `pip install uv`

### Installation

1. Navigate to the logic directory:
   ```bash
   cd neuroflow-logic
   ```
2. Setup environment and install dependencies:
   ```bash
   uv sync
   ```

### Running the API

Start the Flask server for development:
```bash
uv run app.py
```
The API will be available at `http://localhost:5050/api`.

### Building Standalone Executable

To bundle the backend for use within the Electron application:
```bash
./build_backend.sh
```

## 🧪 Testing

We value code quality. Run tests using:
```bash
uv run pytest
```

## 🤝 Contributing

1. **Understand the "White Box" Philosophy**: Prefer implementing algorithms from first principles where possible.
2. **Modularity**: Add new routes in `routes/` and core logic in `models/`.
3. **Documentation**: Update the `node_reference_table` in the root documentation if algorithm behavior changes.

## 📄 License

This project is licensed under the MIT License - see the root LICENSE file for details.
