#!/bin/bash
# Setup script for hong_project environment

echo "Setting up Python virtual environment..."

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies if requirements.txt exists
if [ -f "requirements.txt" ]; then
    echo "Installing dependencies from requirements.txt..."
    pip install -r requirements.txt
fi

echo "Environment setup complete!"
echo "To activate the environment, run: source venv/bin/activate"
echo "To deactivate, run: deactivate"

