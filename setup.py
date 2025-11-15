"""
Setup configuration for FP8 Quantization Toolkit
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read long description from README
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

# Read requirements
requirements = [
    "numpy>=1.20.0",
]

dev_requirements = [
    "pytest>=7.0.0",
    "pytest-cov>=3.0.0",
    "black>=22.0.0",
    "flake8>=4.0.0",
    "mypy>=0.950",
]

setup(
    name="fp8-quantization-toolkit",
    version="0.1.0",
    author="Tim096",
    author_email="your.email@example.com",  # TODO: Update with real email
    description="FP8 quantization research toolkit for deep learning model optimization",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Tim096/tvm-fp8-optimizer",
    packages=find_packages(include=["src", "src.*"]),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": dev_requirements,
        "all": dev_requirements,
    },
    include_package_data=True,
    keywords=[
        "fp8",
        "quantization",
        "deep-learning",
        "model-optimization",
        "machine-learning",
        "tvm",
        "compiler",
    ],
    project_urls={
        "Bug Reports": "https://github.com/Tim096/tvm-fp8-optimizer/issues",
        "Source": "https://github.com/Tim096/tvm-fp8-optimizer",
        "Documentation": "https://github.com/Tim096/tvm-fp8-optimizer/blob/main/README.md",
    },
)
