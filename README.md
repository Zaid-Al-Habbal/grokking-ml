# Grokking-ML

An educational machine learning repository showcasing implementations of fundamental ML algorithms and concepts through Jupyter notebooks and Python scripts. Provides practical examples covering supervised learning, ensemble methods, neural networks, and model validation techniques with real-world datasets.

## 📋 Table of Contents

- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Contents](#contents)
- [Dependencies](#dependencies)
- [License](#license)

## Prerequisites

- **Python**: 3.13 or higher
- **Package Manager**: [uv](https://docs.astral.sh/uv/)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Zaid-Al-Habbal/grokking-ml.git
cd grokking-ml
```

2. Install dependencies using uv:
```bash
uv sync
```

3. Run the main entry point:
```bash
python main.py
```

## Project Structure

```
grokking-ml/
├── decision_trees/              # Decision tree algorithms
├── ensemple_methods/            # Ensemble techniques (Random Forests, AdaBoost, Gradient Boosting, XGBoost)
├── linear-regression/           # Linear regression implementations
├── logistic-regression/         # Binary classification with logistic regression
├── naive-bayes/                 # Naive Bayes classifier
├── neural-networks/             # Deep learning implementations
├── perceptron-algorithm/        # Basic perceptron algorithm
├── svm-and-the-kernal-method/  # Support Vector Machines with kernel methods
├── testing-overfitting-underfitting/  # Model validation and regularization
├── main.py                      # Project entry point
└── pyproject.toml              # Project configuration and dependencies
```

## Usage

### Running Jupyter Notebooks

Each algorithm directory contains interactive Jupyter notebooks. To launch Jupyter:

```bash
jupyter notebook
```

Navigate to any algorithm directory and open the `.ipynb` notebooks to explore implementations and examples.

### Running Python Scripts

Some directories contain standalone Python scripts. For example, in the neural-networks directory:

```bash
python neural-networks/script_name.py
```

## Contents

### Decision Trees
Classification and regression examples using decision tree algorithms with real-world datasets (admission prediction, app recommendations).

### Ensemble Methods
Advanced ensemble techniques including:
- Random Forests
- AdaBoost
- Gradient Boosting
- XGBoost

### Linear Regression
Linear regression implementations with house price prediction examples on Hyderabad housing data.

### Logistic Regression
Binary classification using logistic regression for sentiment analysis (IMDB dataset - 63MB).

### Naive Bayes
Naive Bayes classifier with practical spam email detection application.

### Neural Networks
Deep learning implementations including:
- Graphical examples
- Image recognition
- Housing price prediction

### Perceptron Algorithm
Basic perceptron algorithm implementation with theoretical foundations.

### Support Vector Machines
SVM implementations with kernel methods and circular dataset examples.

### Testing, Overfitting & Underfitting
Model validation techniques and regularization methods with polynomial regression examples.

## Dependencies

### Core Machine Learning Libraries
- **scikit-learn** (1.7.2) - Machine learning algorithms and utilities
- **TensorFlow** (2.20.0) - Neural network implementations
- **XGBoost** (3.1.1) - Gradient boosting framework

### Data & Computation
- **pandas** (2.3.2) - Data manipulation and analysis
- **numpy** (2.3.3) - Numerical computing

### Visualization
- **matplotlib** (3.10.6) - Data visualization
- **Graphviz** (0.21) - Graph visualization (for decision trees)

### Jupyter Support
- **ipykernel** (6.30.1) - Jupyter kernel for Python
- **IPython** (9.5.0) - Interactive Python shell

All dependencies are specified in `pyproject.toml` and can be installed via `uv sync`.

## License

This project is provided for educational purposes. Please refer to the LICENSE file for more details.
