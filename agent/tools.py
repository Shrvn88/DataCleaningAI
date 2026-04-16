"""
tools.py — Pandas-based data cleaning tools used by the LangGraph agent.
Each tool takes a DataFrame, performs one cleaning action, and returns
(cleaned_df, log_message) so the agent can track what changed.
"""

import pandas as pd
import numpy as np


# ─────────────────────────────────────────────
# HELPER: Dataset Profile for LLM Analysis
# ─────────────────────────────────────────────

def get_dataframe_profile(df: pd.DataFrame) -> str:
    """Returns a text summary of the DataFrame for the LLM to reason about."""
    lines = []
    lines.append(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    lines.append(f"Duplicate rows: {df.duplicated().sum()}")
    lines.append("\nColumn Details:")

    for col in df.columns:
        nulls = df[col].isnull().sum()
        null_pct = (nulls / len(df)) * 100
        dtype = str(df[col].dtype)
        unique = df[col].nunique()
        sample = df[col].dropna().head(3).tolist()
        lines.append(
            f"  [{col}] dtype={dtype}, nulls={nulls} ({null_pct:.1f}%), "
            f"unique={unique}, sample={sample}"
        )

    lines.append(f"\nFirst 3 rows:\n{df.head(3).to_string()}")
    return "\n".join(lines)


# ─────────────────────────────────────────────
# TOOL 1: Remove Duplicate Rows
# ─────────────────────────────────────────────

def remove_duplicates(df: pd.DataFrame):
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    return df, f"[remove_duplicates] Removed {removed} duplicate row(s). Rows: {before} → {len(df)}"


# ─────────────────────────────────────────────
# TOOL 2: Handle Missing Values
# ─────────────────────────────────────────────

def handle_missing_values(df: pd.DataFrame):
    actions = []
    cols_to_drop = []

    for col in df.columns:
        nulls = df[col].isnull().sum()
        if nulls == 0:
            continue

        null_pct = nulls / len(df)

        if null_pct > 0.6:
            # Too many missing — drop the column
            cols_to_drop.append(col)
            actions.append(f"dropped column '{col}' ({null_pct*100:.0f}% missing)")

        elif pd.api.types.is_numeric_dtype(df[col]):
            # Fill numeric with median
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            actions.append(f"filled '{col}' with median={median_val:.2f} ({nulls} values)")

        else:
            # Fill categorical with mode
            if not df[col].mode().empty:
                mode_val = df[col].mode()[0]
                df[col] = df[col].fillna(mode_val)
                actions.append(f"filled '{col}' with mode='{mode_val}' ({nulls} values)")

    df = df.drop(columns=cols_to_drop)
    summary = "; ".join(actions) if actions else "no missing values found"
    return df, f"[handle_missing_values] {summary}"


# ─────────────────────────────────────────────
# TOOL 3: Fix Data Types
# ─────────────────────────────────────────────

def fix_data_types(df: pd.DataFrame):
    actions = []

    for col in df.columns:
        if df[col].dtype == object:
            # Try numeric conversion
            converted = pd.to_numeric(df[col], errors='coerce')
            valid_ratio = converted.notna().sum() / len(df)
            if valid_ratio > 0.85:
                df[col] = converted
                actions.append(f"converted '{col}' to numeric")
                continue

            # Try boolean conversion
            bool_map = {'true': True, 'false': False, 'yes': True, 'no': False, '1': True, '0': False}
            lowered = df[col].str.lower().str.strip()
            if lowered.isin(bool_map.keys()).mean() > 0.9:
                df[col] = lowered.map(bool_map)
                actions.append(f"converted '{col}' to boolean")

    summary = "; ".join(actions) if actions else "no type fixes needed"
    return df, f"[fix_data_types] {summary}"


# ─────────────────────────────────────────────
# TOOL 4: Clean Text Columns
# ─────────────────────────────────────────────

def clean_text_columns(df: pd.DataFrame):
    actions = []

    for col in df.columns:
        if df[col].dtype == object:
            original = df[col].copy()

            # Strip leading/trailing whitespace
            df[col] = df[col].str.strip()

            # Normalize internal multiple spaces
            df[col] = df[col].str.replace(r'\s+', ' ', regex=True)

            # Title-case if it looks like a name/label column
            unique_ratio = df[col].nunique() / len(df)
            if unique_ratio < 0.5:
                df[col] = df[col].str.title()

            changes = (df[col] != original).sum()
            if changes > 0:
                actions.append(f"cleaned '{col}' ({changes} cells fixed)")

    summary = "; ".join(actions) if actions else "no text cleaning needed"
    return df, f"[clean_text_columns] {summary}"


# ─────────────────────────────────────────────
# TOOL 5: Remove / Clip Outliers (IQR method)
# ─────────────────────────────────────────────

def remove_outliers(df: pd.DataFrame):
    actions = []

    for col in df.select_dtypes(include=[np.number]).columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        if IQR == 0:
            continue

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()

        if outliers > 0:
            df[col] = df[col].clip(lower, upper)
            actions.append(f"clipped {outliers} outlier(s) in '{col}' [{lower:.2f}, {upper:.2f}]")

    summary = "; ".join(actions) if actions else "no outliers found"
    return df, f"[remove_outliers] {summary}"


# ─────────────────────────────────────────────
# TOOL 6: Standardize Date Columns
# ─────────────────────────────────────────────

def standardize_dates(df: pd.DataFrame):
    actions = []

    for col in df.columns:
        if df[col].dtype == object:
            try:
                converted = pd.to_datetime(df[col], infer_datetime_format=True, errors='coerce')
                valid_ratio = converted.notna().sum() / len(df)
                if valid_ratio > 0.7:
                    df[col] = converted.dt.strftime('%Y-%m-%d')
                    actions.append(f"standardized '{col}' to YYYY-MM-DD")
            except Exception:
                pass

    summary = "; ".join(actions) if actions else "no date columns found"
    return df, f"[standardize_dates] {summary}"
