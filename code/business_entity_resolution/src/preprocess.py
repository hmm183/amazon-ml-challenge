"""
High-performance text preprocessing and canonicalization using Polars.
Handles Unicode NFC normalization, multi-lingual scripts (English, French, Hindi, Bengali),
noise removal, and country-specific postal code extraction.
"""
import re
from unicodedata import normalize
import polars as pl
from text_unidecode import unidecode
from .config import LEGAL_SUFFIXES, NOISE_WORDS

def clean_text_nfc(val: str) -> str:
    if not val:
        return ""
    # NFC unifies canonical decomposition accents (e.g. e + accent -> single unicode char)
    return normalize("NFC", str(val).lower()).strip()

def safe_transliterate(val: str) -> str:
    if not val:
        return ""
    try:
        res = unidecode(str(val)).lower().strip()
        # Collapse repeated letters from Indic mapping (dd -> d, tt -> t, etc.)
        res = re.sub(r"([a-z])\1+", r"\1", res)
        # Remove legal suffixes from transliteration
        res = re.sub(LEGAL_SUFFIXES, " ", res)
        res = re.sub(r"\s+", " ", res).strip()
        return res
    except Exception:
        return str(val).lower().strip()

def extract_door_or_plot(addr: str) -> str:
    if not addr:
        return ""
    m = re.search(r"\b([a-z]?\d{1,4}[-/]?[a-z\d]{0,4})\b", addr.lower())
    if m:
        val = m.group(1).replace("-", "").replace("/", "")
        if len(val) >= 2 and any(c.isdigit() for c in val):
            return val
    return ""

def preprocess_dataframe(df_or_path) -> pl.DataFrame:
    """
    Applies unified preprocessing on an entity source table.
    Expects columns: ['entity_id', 'business_name', 'business_address', 'country']
    """
    if isinstance(df_or_path, str):
        df = pl.read_csv(df_or_path, separator="\t")
    else:
        df = df_or_path

    # Fill nulls
    df = df.with_columns([
        pl.col("business_name").fill_null("").alias("raw_name"),
        pl.col("business_address").fill_null("").alias("raw_addr"),
        pl.col("country").fill_null("Unknown").alias("country")
    ])

    # 1. Base lowercase & Unicode NFC normalization
    # Map elements handles python unicode normalization accurately
    df = df.with_columns([
        pl.col("raw_name").map_elements(clean_text_nfc, return_dtype=pl.Utf8).alias("norm_name"),
        pl.col("raw_addr").map_elements(clean_text_nfc, return_dtype=pl.Utf8).alias("norm_addr")
    ])

    # 2. Punctuation cleaning (Rust regex \w preserves all Unicode letters and digits)
    CLEAN_PUNCT = r"[^\w\s]"
    df = df.with_columns([
        pl.col("norm_name").str.replace_all(CLEAN_PUNCT, " ").str.replace_all(r"\s+", " ").str.strip_chars().alias("name_nopunct"),
        pl.col("norm_addr").str.replace_all(NOISE_WORDS, " ")
          .str.replace_all(CLEAN_PUNCT, " ").str.replace_all(r"\s+", " ").str.strip_chars().alias("clean_addr")
    ])

    # 3. Canonicalized clean name without legal suffixes
    df = df.with_columns([
        pl.col("name_nopunct").str.replace_all(LEGAL_SUFFIXES, " ")
          .str.replace_all(r"\s+", " ").str.strip_chars().alias("clean_name")
    ])

    # If clean_name became empty after suffix removal (e.g. "Enterprises Inc"), fallback to name_nopunct
    df = df.with_columns([
        pl.when(pl.col("clean_name").str.len_chars() < 2)
          .then(pl.col("name_nopunct"))
          .otherwise(pl.col("clean_name"))
          .alias("clean_name")
    ])

    # 4. Extract first word token of business name for fast blocking
    df = df.with_columns([
        pl.col("clean_name").str.split(" ").list.first().fill_null("").alias("first_token")
    ])

    # 5. Country-specific postal codes
    df = df.with_columns([
        pl.when(pl.col("country") == "US")
          .then(pl.col("clean_addr").str.extract(r"\b(\d{5}(?:-\d{4})?)\b", 1))
          .when(pl.col("country") == "India")
          .then(pl.col("clean_addr").str.extract(r"\b([1-9]\d{5})\b", 1))
          .when(pl.col("country") == "France")
          .then(pl.col("clean_addr").str.extract(r"\b(\d{5})\b", 1))
          .otherwise(pl.lit(None))
          .alias("postal_code")
    ])

    # 6. Transliterated text for multi-lingual cross-script matching (with phonetic collapse)
    df = df.with_columns([
        pl.col("raw_name").map_elements(safe_transliterate, return_dtype=pl.Utf8).alias("translit_name"),
        pl.col("clean_addr").map_elements(safe_transliterate, return_dtype=pl.Utf8).alias("translit_addr"),
        pl.col("clean_addr").map_elements(extract_door_or_plot, return_dtype=pl.Utf8).alias("door_plot")
    ])

    # Combined representations for TF-IDF
    df = df.with_columns([
        (pl.col("clean_name") + " " + pl.col("translit_name")).str.strip_chars().alias("name_combined"),
        (pl.col("clean_name") + " " + pl.col("translit_name") + " " + pl.col("clean_addr") + " " + pl.col("translit_addr")).alias("text_full")
    ])

    return df

