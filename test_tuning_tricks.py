"""
test_tuning_tricks.py
Tests post-processing strategies (singleton gating, margin filtering, source quotas)
on the predictions from test_solution_prototype to see their exact quantitative impact.
"""
import sys
from pathlib import Path
import polars as pl
import numpy as np

REPO_SRC = Path.cwd() / "code" / "business_entity_resolution"
sys.path.insert(0, str(REPO_SRC))

from independent_evaluator import evaluate_entity_resolution_independent

# Let's test on the test set from test_solution_prototype
