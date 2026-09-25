"""
analyze_test_distribution.py
Analyzes the error distribution of test_solution_prototype.py
"""
import sys
from pathlib import Path
import polars as pl
import numpy as np

# We can re-evaluate the test predictions and ground truth from the last run if we save them,
# or we can run the test prediction step and output detailed entity stats.
