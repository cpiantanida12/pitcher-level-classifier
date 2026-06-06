from setuptools import setup, find_packages

setup(
    name="pitcher-level-classifier",
    version="0.1.0",
    description="Binary classifier to distinguish professional from amateur pitchers using biomechanical features",
    author="Christian",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "pandas>=1.5.0",
        "numpy>=1.21.0",
        "scikit-learn>=1.2.0",
        "xgboost>=1.7.0",
        "shap>=0.41.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.12.0",
        "joblib>=1.2.0",
    ],
    extras_require={
        "dev": [
            "jupyter>=1.0.0",
            "pytest>=7.0.0",
        ]
    },
)
