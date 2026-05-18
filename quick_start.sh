#!/bin/bash

# Quick Start Script for Dissertation ML Project
# Author: Sergiy Shcherbakov

echo "========================================"
echo "Dissertation ML Project - Quick Start"
echo "========================================"
echo ""

# Check Python version
echo "1. Checking Python version..."
python --version
echo ""

# Create virtual environment
echo "2. Creating virtual environment..."
python -m venv venv
echo "✅ Virtual environment created"
echo ""

# Activate virtual environment
echo "3. Activating virtual environment..."
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi
echo "✅ Virtual environment activated"
echo ""

# Install dependencies
echo "4. Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt
echo "✅ Dependencies installed"
echo ""

# Create directory structure
echo "5. Creating directory structure..."
python -c "from utils.helpers import create_directory_structure; create_directory_structure()"
echo "✅ Directories created"
echo ""

# Generate dataset
echo "6. Generating synthetic dataset..."
echo "   This will create 10,000 samples (may take 1-2 minutes)"
python scripts/generate_synthetic.py
echo "✅ Dataset generated"
echo ""

echo "========================================"
echo "Setup Complete! 🎉"
echo "========================================"
echo ""
echo "Next steps:"
echo "  1. Inspect data: ls data/processed/tabular/"
echo "  2. Train GAT: python scripts/train_gat.py"
echo "  3. Train baselines: python scripts/train_baseline.py"
echo "  4. Evaluate: python scripts/evaluate.py"
echo ""
echo "For more info, see README.md"
