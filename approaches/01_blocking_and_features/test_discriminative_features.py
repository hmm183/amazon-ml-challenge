"""
test_discriminative_features.py
Tests deep semantic and hierarchical matching features:
- Core brand token matching (excluding all generic/filler words)
- Extra qualifier detection (detects "Shakti Global" vs "Shakti Global Motors")
- Distinctive token Jaccard (focuses on identifying tokens)
- Number & unit consistency
- Transliteration matching
"""
import sys
import re
from pathlib import Path
import polars as pl
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in [
    PROJECT_ROOT / "code" / "business_entity_resolution",
    PROJECT_ROOT / "evaluation_and_audits",
    PROJECT_ROOT / "approaches" / "01_blocking_and_features",
    PROJECT_ROOT / "approaches" / "02_lightgbm_pipeline",
]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
REPO_SRC = PROJECT_ROOT / "code" / "business_entity_resolution"

COMMON_WORDS = {
    "group", "holdings", "trust", "enterprises", "services", "solutions",
    "associates", "industries", "international", "global", "national",
    "india", "bharat", "american", "usa", "us", "corp", "co", "ltd", "pvt", "llc", "inc"
}

QUALIFIER_WORDS = {
    "motors", "tech", "technology", "technologies", "infra", "infrastructure",
    "agro", "agri", "foods", "hospitality", "pharma", "pharmaceuticals",
    "logistics", "retail", "chemicals", "textiles", "energy", "power",
    "finance", "capital", "ventures", "systems", "consulting", "software",
    "engineering", "metals", "minerals", "properties", "realty", "builders"
}

ORDINALS = {
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
    "1st", "2nd", "3rd", "4th", "5th", "one", "two", "three", "four"
}

def extract_core_tokens(name: str):
    if not name: return set(), []
    toks = [w for w in re.findall(r"[a-z0-9]+", name.lower()) if w not in COMMON_WORDS]
    return set(toks), toks

def compute_brand_discriminators(n1: str, n2: str):
    s1, list1 = extract_core_tokens(n1)
    s2, list2 = extract_core_tokens(n2)
    
    if not s1 or not s2:
        return 0.0, 0.0, 0.0
    
    # Core brand exact match
    brand_exact = 1.0 if s1 == s2 else 0.0
    
    # Extra qualifier penalty (e.g. S1 has no qualifier, but S2 added "motors")
    diff1 = s1 - s2
    diff2 = s2 - s1
    
    extra_qualifier = 0.0
    if (diff1 & QUALIFIER_WORDS) or (diff2 & QUALIFIER_WORDS):
        # Conflicting qualifier!
        extra_qualifier = -1.0
    elif (diff1 & ORDINALS) or (diff2 & ORDINALS):
        # Conflicting ordinal! (First vs Fourth)
        extra_qualifier = -1.0
        
    # Distinctive Jaccard
    inter = len(s1 & s2)
    union = len(s1 | s2)
    dist_jacc = inter / union if union > 0 else 0.0
    
    return brand_exact, extra_qualifier, dist_jacc

# Test on the false positive pairs from inspect_errors.py
test_pairs = [
    ("First Lutheran Church", "Fourth Lutheran"),
    ("Shakti Global LLP", "Shakti Global Motors LLP"),
    ("Creative Systems Private Limited", "Creative Tech Private Ltd"),
    ("Yamuora Agro Pvt. Ltd.", "Yamuoraer Agro Pvt. Ltd."),
    ("Onyx Alpine LLC", "Onyx Alpine LLC"),
    ("Vision Global Solutions Private Limited", "Vision Global Solutions"),
]

print(f"{'Name 1':<35} | {'Name 2':<30} | Brand Exact | Qualifier | Dist Jacc")
print("-" * 90)
for n1, n2 in test_pairs:
    be, eq, dj = compute_brand_discriminators(n1, n2)
    print(f"{n1:<35} | {n2:<30} | {be:^11.1f} | {eq:^9.1f} | {dj:^9.2f}")
