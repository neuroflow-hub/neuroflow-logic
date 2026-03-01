#!/bin/bash

# Ensure we are in the backend directory
cd "$(dirname "$0")"

# Clean previous builds
rm -rf build dist

# Run PyInstaller
# --onefile: Create a single executable
# --name: Name of the executable
# --add-data: Include .env example or other resources if needed (not strict requirement for .env as it's runtime)
# --clean: Clean PyInstaller cache
uv run pyinstaller --noconfirm --onefile --clean --name neuroflow-backend app.py

echo "Build complete. Executable is in dist/neuroflow-backend"

