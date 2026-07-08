# -*- coding: utf-8 -*-
"""
BoD--RR public-data pipeline for Lowy Institute Asia Power Index.

功能：
1. 自动抓取 Lowy Asia Power Index 2025 的 8 个主维度得分，或读取本地 CSV；
2. 整理为候选方案 × 准则表现矩阵；
3. 使用 Lowy 官方权重作为中央决策者名义偏好中心 theta0；
4. 计算候选者绝对优势，输出 CSV；
5. 计算候选者相对优势，包括单一竞争方案 rho_ik^+ 与多竞争方案 BoD，输出 CSV；
6. 计算候选者相对鲁棒 RR，输出 CSV；
7. 基于 BoD--RR 二维支配关系做前沿分层，输出 CSV；
8. 绘制论文图；
9. 对中央决策者偏好半径 Gamma_theta 做敏感性分析；
10. 做对比分析：官方权重、等权、完全自由 BoD、有限 BoD--RR、单挑上界等。

推荐运行：
    python bod_rr_lowy_pipeline.py --run-all

若官网页面结构变化，可以手动整理一个 CSV 后运行：
    python bod_rr_lowy_pipeline.py --run-all --input-csv data/raw/lowy_8_measures.csv

手动 CSV 推荐宽表格式：
    candidate_id,Economic capability,Military capability,Resilience,Future resources,Economic relationships,Defence networks,Diplomatic influence,Cultural influence

仅测试代码结构：
    python bod_rr_lowy_pipeline.py --run-all --demo

依赖：
    pandas numpy scipy matplotlib requests beautifulsoup4 lxml
其中 requests / beautifulsoup4 / lxml 只用于自动抓取网页；手动 CSV 模式不一定需要。
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import kendalltau, spearmanr


# ============================================================
# 0. Global utilities
# ============================================================

EPS = 1e-9


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_float(x, default=np.nan):
    try:
        if pd.isna(x):
            return default
        if isinstance(x, str):
            x = x.replace(",", "").strip()
        return float(x)
    except Exception:
        return default


def natural_key(x):
    parts = re.split(r"(\d+)", str(x))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def json_dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=False)


def write_csv(df: pd.DataFrame, path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def read_csv_flexible(path_or_url: str, nrows: Optional[int] = None) -> pd.DataFrame:
    """Read CSV robustly. Supports comma/semicolon/tab separated files."""
    try:
        return pd.read_csv(path_or_url, nrows=nrows)
    except Exception:
        pass
    for sep in [";", "\t", "|"]:
        try:
            df = pd.read_csv(path_or_url, sep=sep, nrows=nrows)
            if df.shape[1] > 1:
                return df
        except Exception:
            continue
    # final attempt with python engine auto sniff
    return pd.read_csv(path_or_url, sep=None, engine="python", nrows=nrows)


def setup_chinese_font():
    """Use common Chinese fonts if available; keep Latin text readable."""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = [
        "SimSun", "Microsoft YaHei", "KaiTi", "SimHei",
        "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC",
        "Arial Unicode MS", "DejaVu Sans",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# 1. Download public dataset
# ============================================================

LOWY_BASE_URL = "https://power.lowyinstitute.org"

LOWY_MEASURES = [
    "Economic capability",
    "Military capability",
    "Resilience",
    "Future resources",
    "Economic relationships",
    "Defence networks",
    "Diplomatic influence",
    "Cultural influence",
]

LOWY_SLUGS = {
    "Comprehensive power": "power",
    "Economic capability": "economic-capability",
    "Military capability": "military-capability",
    "Resilience": "resilience",
    "Future resources": "future-resources",
    "Economic relationships": "economic-relationships",
    "Defence networks": "defence-networks",
    "Diplomatic influence": "diplomatic-influence",
    "Cultural influence": "cultural-influence",
}

# Lowy 官方 8 个主维度权重。来源：Asia Power Index methodology.
LOWY_OFFICIAL_WEIGHTS = {
    "Economic capability": 0.175,
    "Military capability": 0.175,
    "Resilience": 0.100,
    "Future resources": 0.100,
    "Economic relationships": 0.150,
    "Defence networks": 0.100,
    "Diplomatic influence": 0.100,
    "Cultural influence": 0.100,
}

LOWY_EXPECTED_COUNTRIES = [
    "United States", "China", "India", "Japan", "Russia", "Australia", "South Korea",
    "Singapore", "Indonesia", "Malaysia", "Thailand", "Vietnam", "New Zealand",
    "Taiwan", "Philippines", "Pakistan", "North Korea", "Brunei", "Cambodia",
    "Bangladesh", "Sri Lanka", "Laos", "Myanmar", "Mongolia", "Nepal",
    "Timor-Leste", "Papua New Guinea",
]


def _plain_text_from_html(html: str) -> str:
    try:
        from bs4 import BeautifulSoup
        return BeautifulSoup(html, "html.parser").get_text("\n")
    except Exception:
        txt = re.sub(r"<script[\s\S]*?</script>", "\n", html, flags=re.I)
        txt = re.sub(r"<style[\s\S]*?</style>", "\n", txt, flags=re.I)
        txt = re.sub(r"<[^>]+>", "\n", txt)
        txt = re.sub(r"&nbsp;", " ", txt)
        txt = re.sub(r"&amp;", "&", txt)
        return txt


def _fetch_url_text(url: str, timeout: int = 30) -> str:
    try:
        import requests
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; BoD-RR research pipeline; +https://power.lowyinstitute.org/)"
        }
        r = requests.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
        return r.text
    except Exception:
        # urllib fallback
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")


def _parse_lowy_rankings_from_text(text: str, measure: str) -> pd.DataFrame:
    """Parse Lowy ranking lines like '1 87.8 United States' from a data page."""
    rows = []
    lines = [re.sub(r"\s+", " ", x).strip() for x in text.splitlines()]

    # Restrict to the ranking section if possible.
    start_idx = 0
    for idx, line in enumerate(lines):
        if line.lower().startswith("weighting") or line.lower() == "rank score trend country / territory":
            start_idx = idx
            break
    end_idx = len(lines)
    for idx in range(start_idx + 1, len(lines)):
        if lines[idx].strip().lower() == "indicators":
            end_idx = idx
            break

    # Some pages have each item as one line; some have country split by tags. Try line parser first.
    for line in lines[start_idx:end_idx]:
        m = re.match(r"^(\d{1,2})\s+([0-9]+(?:\.[0-9]+)?)\s+(?:(?:[+\-−]\d+|—|-)\s+)?(.+?)$", line)
        if not m:
            continue
        rank = int(m.group(1))
        score = float(m.group(2))
        country = m.group(3).strip(" -—")
        if not country or country.lower() in {"year", "weighting"}:
            continue
        # Clean occasional trailing UI text.
        country = re.sub(r"\s+(Super Powers|Major Powers|Middle Powers|Minor Powers).*$", "", country).strip()
        rows.append({"candidate_id": country, "raw_criterion": measure, "raw_value": score, "rank": rank})

    if len(rows) >= 20:
        return pd.DataFrame(rows)

    # Fallback: parse against known country names in a normalized text window.
    window = " \n".join(lines[start_idx:end_idx])
    rows = []
    for country in LOWY_EXPECTED_COUNTRIES:
        pat = r"(\d{1,2})\s+([0-9]+(?:\.[0-9]+)?)\s+(?:(?:[+\-−]\d+|—|-)\s+)?" + re.escape(country) + r"(?=\s|$)"
        m = re.search(pat, window)
        if m:
            rows.append({
                "candidate_id": country,
                "raw_criterion": measure,
                "raw_value": float(m.group(2)),
                "rank": int(m.group(1)),
            })
    if len(rows) < 20:
        raise RuntimeError(f"Could not parse enough rows for measure={measure}. Parsed {len(rows)} rows.")
    return pd.DataFrame(rows)


def scrape_lowy_data(output_dir: Path, year: int = 2025) -> Path:
    """Scrape 2025 rankings for comprehensive power and eight measures from Lowy pages."""
    raw_dir = ensure_dir(output_dir / "data" / "raw")
    all_rows = []
    meta_rows = []
    for measure, slug in LOWY_SLUGS.items():
        url = f"{LOWY_BASE_URL}/data/{slug}/"
        print(f"[data] Scraping {measure}: {url}")
        html = _fetch_url_text(url)
        text = _plain_text_from_html(html)
        df = _parse_lowy_rankings_from_text(text, measure)
        df["year"] = int(year)
        df["source_url"] = url
        all_rows.append(df)
        meta_rows.append({"measure": measure, "url": url, "rows": len(df)})

    long_df = pd.concat(all_rows, ignore_index=True)
    out_long = raw_dir / "lowy_asia_power_index_long_raw.csv"
    write_csv(long_df, out_long)
    write_csv(pd.DataFrame(meta_rows), raw_dir / "download_metadata.csv")

    wide = long_df.pivot_table(index="candidate_id", columns="raw_criterion", values="raw_value", aggfunc="mean").reset_index()
    out_wide = raw_dir / "lowy_asia_power_index_wide_raw.csv"
    write_csv(wide, out_wide)
    print(f"[data] Saved raw Lowy data: {out_wide}")
    return out_wide


def download_dataset(output_dir: Path, input_csv: Optional[str] = None, demo: bool = False, year: int = 2025) -> Path:
    raw_dir = ensure_dir(output_dir / "data" / "raw")
    if demo:
        path = raw_dir / "demo_lowy_raw.csv"
        make_demo_dataset(path)
        print(f"[demo] Generated demo dataset: {path}")
        return path

    if input_csv:
        src = Path(input_csv)
        if not src.exists():
            raise FileNotFoundError(f"input_csv does not exist: {src}")
        dst = raw_dir / src.name
        if src.resolve() != dst.resolve():
            dst.write_bytes(src.read_bytes())
        print(f"[data] Copied local CSV: {dst}")
        return dst

    try:
        return scrape_lowy_data(output_dir, year=year)
    except Exception as e:
        # Lowy pages are rendered differently across environments. If the live
        # scraper cannot read the ranking table, fall back to an embedded 2025
        # snapshot transcribed from the public Lowy data pages. This keeps the
        # whole pipeline reproducible and avoids manual CSV preparation.
        fallback = raw_dir / f"lowy_asia_power_index_{year}_embedded_snapshot.csv"
        if int(year) == 2025:
            make_embedded_lowy_2025_dataset(fallback)
            meta = pd.DataFrame([{
                "source": "embedded_public_snapshot",
                "year": int(year),
                "note": (
                    "Live scrape failed; used embedded 2025 Asia Power Index scores "
                    "for comprehensive power and eight major measures."
                ),
                "last_error": str(e),
            }])
            write_csv(meta, raw_dir / "download_metadata_embedded_fallback.csv")
            print(f"[data] Live scrape failed; using embedded 2025 snapshot: {fallback}")
            print(f"[data] Original scrape error: {e}")
            return fallback
        raise RuntimeError(
            "Failed to scrape Lowy Asia Power Index automatically. "
            "Please download/prepare a CSV manually and rerun with --input-csv. "
            "Recommended wide format: candidate_id + eight Lowy measure columns. "
            f"Last error: {e}"
        )


def make_embedded_lowy_2025_dataset(path: Path) -> None:
    """
    Embedded 2025 Lowy Asia Power Index snapshot.

    The live website is sometimes rendered by JavaScript in a way that simple
    requests/BeautifulSoup cannot parse. This fallback uses the public 2025
    ranking scores for the eight major measures plus comprehensive power.
    It is intended as a reproducible fallback, not as a replacement for
    checking the latest Lowy data when writing the paper.
    """
    rows = [
        {"candidate_id":"United States","Comprehensive power":80.5,"Economic capability":87.8,"Military capability":88.9,"Resilience":84.3,"Future resources":77.3,"Economic relationships":56.8,"Defence networks":81.4,"Diplomatic influence":82.7,"Cultural influence":84.2},
        {"candidate_id":"China","Comprehensive power":73.7,"Economic capability":86.0,"Military capability":70.6,"Resilience":70.0,"Future resources":73.9,"Economic relationships":95.6,"Defence networks":18.9,"Diplomatic influence":97.7,"Cultural influence":58.7},
        {"candidate_id":"India","Comprehensive power":40.0,"Economic capability":27.1,"Military capability":48.0,"Resilience":55.5,"Future resources":55.1,"Economic relationships":19.7,"Defence networks":16.4,"Diplomatic influence":70.8,"Cultural influence":41.5},
        {"candidate_id":"Japan","Comprehensive power":38.8,"Economic capability":25.4,"Military capability":30.1,"Resilience":34.3,"Future resources":11.3,"Economic relationships":36.9,"Defence networks":56.5,"Diplomatic influence":85.4,"Cultural influence":48.5},
        {"candidate_id":"Russia","Comprehensive power":32.1,"Economic capability":13.3,"Military capability":55.4,"Resilience":69.6,"Future resources":21.3,"Economic relationships":8.3,"Defence networks":23.1,"Diplomatic influence":57.7,"Cultural influence":16.9},
        {"candidate_id":"Australia","Comprehensive power":31.8,"Economic capability":12.4,"Military capability":26.1,"Resilience":42.5,"Future resources":9.8,"Economic relationships":24.2,"Defence networks":62.6,"Diplomatic influence":65.7,"Cultural influence":33.2},
        {"candidate_id":"South Korea","Comprehensive power":31.5,"Economic capability":18.3,"Military capability":33.2,"Resilience":34.8,"Future resources":11.0,"Economic relationships":28.4,"Defence networks":40.5,"Diplomatic influence":66.5,"Cultural influence":29.5},
        {"candidate_id":"Singapore","Comprehensive power":26.8,"Economic capability":15.1,"Military capability":25.0,"Resilience":29.1,"Future resources":7.7,"Economic relationships":32.5,"Defence networks":26.8,"Diplomatic influence":56.9,"Cultural influence":28.6},
        {"candidate_id":"Indonesia","Comprehensive power":22.5,"Economic capability":10.1,"Military capability":15.9,"Resilience":34.5,"Future resources":12.8,"Economic relationships":18.5,"Defence networks":14.8,"Diplomatic influence":67.2,"Cultural influence":22.1},
        {"candidate_id":"Malaysia","Comprehensive power":20.6,"Economic capability":8.1,"Military capability":10.1,"Resilience":32.1,"Future resources":6.5,"Economic relationships":19.7,"Defence networks":13.8,"Diplomatic influence":58.8,"Cultural influence":32.9},
        {"candidate_id":"Thailand","Comprehensive power":20.1,"Economic capability":8.0,"Military capability":14.8,"Resilience":29.4,"Future resources":5.2,"Economic relationships":18.9,"Defence networks":17.6,"Diplomatic influence":52.1,"Cultural influence":28.8},
        {"candidate_id":"Vietnam","Comprehensive power":19.9,"Economic capability":7.3,"Military capability":19.9,"Resilience":23.9,"Future resources":8.5,"Economic relationships":19.8,"Defence networks":12.0,"Diplomatic influence":59.5,"Cultural influence":17.6},
        {"candidate_id":"New Zealand","Comprehensive power":16.8,"Economic capability":5.9,"Military capability":10.3,"Resilience":39.3,"Future resources":3.7,"Economic relationships":11.5,"Defence networks":30.3,"Diplomatic influence":37.8,"Cultural influence":11.4},
        {"candidate_id":"Taiwan","Comprehensive power":15.7,"Economic capability":13.2,"Military capability":20.8,"Resilience":27.4,"Future resources":7.4,"Economic relationships":16.7,"Defence networks":9.9,"Diplomatic influence":16.6,"Cultural influence":11.6},
        {"candidate_id":"Philippines","Comprehensive power":15.2,"Economic capability":5.4,"Military capability":10.2,"Resilience":22.0,"Future resources":6.3,"Economic relationships":10.6,"Defence networks":18.2,"Diplomatic influence":48.8,"Cultural influence":13.2},
        {"candidate_id":"Pakistan","Comprehensive power":14.5,"Economic capability":2.8,"Military capability":23.6,"Resilience":29.1,"Future resources":12.2,"Economic relationships":3.9,"Defence networks":13.8,"Diplomatic influence":32.8,"Cultural influence":5.0},
        {"candidate_id":"North Korea","Comprehensive power":12.8,"Economic capability":2.5,"Military capability":31.1,"Resilience":39.9,"Future resources":4.7,"Economic relationships":0.6,"Defence networks":9.8,"Diplomatic influence":12.2,"Cultural influence":1.3},
        {"candidate_id":"Brunei","Comprehensive power":10.6,"Economic capability":3.4,"Military capability":5.0,"Resilience":31.0,"Future resources":2.3,"Economic relationships":8.6,"Defence networks":4.0,"Diplomatic influence":33.5,"Cultural influence":7.4},
        {"candidate_id":"Cambodia","Comprehensive power":9.5,"Economic capability":2.4,"Military capability":5.6,"Resilience":15.3,"Future resources":2.0,"Economic relationships":8.7,"Defence networks":9.4,"Diplomatic influence":34.8,"Cultural influence":7.0},
        {"candidate_id":"Bangladesh","Comprehensive power":9.0,"Economic capability":3.2,"Military capability":5.2,"Resilience":25.3,"Future resources":7.0,"Economic relationships":2.2,"Defence networks":5.8,"Diplomatic influence":26.5,"Cultural influence":7.1},
        {"candidate_id":"Sri Lanka","Comprehensive power":7.8,"Economic capability":1.9,"Military capability":6.1,"Resilience":24.6,"Future resources":2.7,"Economic relationships":2.6,"Defence networks":4.6,"Diplomatic influence":21.2,"Cultural influence":6.7},
        {"candidate_id":"Laos","Comprehensive power":7.2,"Economic capability":1.4,"Military capability":1.9,"Resilience":18.2,"Future resources":0.8,"Economic relationships":7.2,"Defence networks":4.2,"Diplomatic influence":27.9,"Cultural influence":4.4},
        {"candidate_id":"Myanmar","Comprehensive power":7.1,"Economic capability":1.2,"Military capability":6.1,"Resilience":14.5,"Future resources":2.0,"Economic relationships":6.1,"Defence networks":1.2,"Diplomatic influence":24.6,"Cultural influence":7.0},
        {"candidate_id":"Mongolia","Comprehensive power":6.0,"Economic capability":1.8,"Military capability":2.3,"Resilience":23.8,"Future resources":1.6,"Economic relationships":1.7,"Defence networks":2.5,"Diplomatic influence":19.7,"Cultural influence":2.5},
        {"candidate_id":"Nepal","Comprehensive power":5.0,"Economic capability":1.0,"Military capability":3.0,"Resilience":17.7,"Future resources":1.6,"Economic relationships":0.9,"Defence networks":3.7,"Diplomatic influence":13.5,"Cultural influence":5.0},
        {"candidate_id":"Timor-Leste","Comprehensive power":4.8,"Economic capability":0.4,"Military capability":0.3,"Resilience":17.0,"Future resources":0.0,"Economic relationships":0.9,"Defence networks":0.0,"Diplomatic influence":25.3,"Cultural influence":2.7},
        {"candidate_id":"Papua New Guinea","Comprehensive power":4.6,"Economic capability":0.7,"Military capability":0.6,"Resilience":21.8,"Future resources":0.7,"Economic relationships":2.6,"Defence networks":0.3,"Diplomatic influence":15.1,"Cultural influence":2.2},
    ]
    df = pd.DataFrame(rows)
    ordered_cols = ["candidate_id", "Comprehensive power"] + LOWY_MEASURES
    df = df[ordered_cols]
    write_csv(df, path)


def make_demo_dataset(path: Path) -> None:
    """Synthetic Lowy-like wide dataset for testing code structure only."""
    countries = LOWY_EXPECTED_COUNTRIES[:18]
    criteria = LOWY_MEASURES
    rng = np.random.default_rng(20260708)
    base = rng.uniform(5, 45, size=(len(countries), len(criteria)))
    # Superpower-like structure.
    base[0, :] += np.array([42, 44, 22, 18, 38, 35, 30, 25])
    base[1, :] += np.array([40, 36, 20, 20, 42, 15, 34, 16])
    base[2, :] += np.array([15, 13, 10, 22, 8, 5, 10, 8])
    base[3, :] += np.array([14, 9, 20, 6, 12, 10, 12, 20])
    base[5, :] += np.array([8, 8, 24, 7, 10, 20, 20, 18])
    X = np.clip(base, 0.1, 100.0)
    df = pd.DataFrame(X, columns=criteria)
    df.insert(0, "candidate_id", countries)
    # Add comprehensive power calculated by official weights for reference.
    w = np.array([LOWY_OFFICIAL_WEIGHTS[c] for c in criteria])
    df["Comprehensive power"] = X @ w
    write_csv(df, path)

# ============================================================
# 2. Data processing
# ============================================================

COUNTRY_CANDIDATES = [
    "candidate_id", "country", "country name", "country / territory", "country/territory",
    "territory", "economy", "name", "location",
]

VALUE_CANDIDATES = ["raw_value", "value", "score", "obs_value", "observation value", "indicator value"]
INDICATOR_CANDIDATES = ["raw_criterion", "criterion", "measure", "indicator", "variable", "series"]
TIME_CANDIDATES = ["year", "time", "time_period", "period"]

MEASURE_ALIASES = {
    "Economic capability": ["economic capability", "economy capability"],
    "Military capability": ["military capability"],
    "Resilience": ["resilience"],
    "Future resources": ["future resources", "future resource"],
    "Economic relationships": ["economic relationships", "economic relationship"],
    "Defence networks": ["defence networks", "defense networks", "defence network", "defense network"],
    "Diplomatic influence": ["diplomatic influence"],
    "Cultural influence": ["cultural influence"],
}

NON_CRITERION_PATTERNS = [
    "rank", "trend", "year", "source", "url", "note", "notes", "code", "flag", "category",
]


def normalize_col_name(c: str) -> str:
    return re.sub(r"\s+", " ", str(c).strip()).lower()


def canonical_measure_name(name: str) -> Optional[str]:
    s = normalize_col_name(name)
    for canon, aliases in MEASURE_ALIASES.items():
        if s == normalize_col_name(canon) or any(a in s for a in aliases):
            return canon
    if s in {"comprehensive power", "power", "overall power", "total power"}:
        return "Comprehensive power"
    return None


def find_first_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    norm_map = {normalize_col_name(c): c for c in columns}
    for cand in candidates:
        if cand in norm_map:
            return norm_map[cand]
    for c in columns:
        nc = normalize_col_name(c)
        if any(cand in nc for cand in candidates):
            return c
    return None


def is_metadata_column(c: str) -> bool:
    if canonical_measure_name(c) in LOWY_MEASURES:
        return False
    nc = normalize_col_name(c)
    # Use conservative metadata detection; avoid treating "Future resources" as metadata because it contains "source".
    for p in NON_CRITERION_PATTERNS:
        if nc == p or nc.startswith(p + " ") or nc.endswith(" " + p):
            return True
    return False


def choose_latest_if_time(df: pd.DataFrame, group_cols: List[str], value_col: str) -> pd.DataFrame:
    time_col = find_first_column(df.columns, TIME_CANDIDATES)
    if time_col is None:
        return df
    tmp = df.copy()
    tmp["__time_num__"] = pd.to_numeric(tmp[time_col], errors="coerce")
    if tmp["__time_num__"].notna().sum() == 0:
        return df
    tmp = tmp.sort_values("__time_num__")
    tmp = tmp.dropna(subset=[value_col])
    return tmp.groupby(group_cols, as_index=False).tail(1).drop(columns=["__time_num__"])


def _wide_or_long_to_raw_matrix(raw: pd.DataFrame, proc_dir: Path) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    country_col = find_first_column(raw.columns, COUNTRY_CANDIDATES)
    if country_col is None:
        raise ValueError(f"Cannot infer country column. Columns are: {list(raw.columns)}")

    value_col = find_first_column(raw.columns, VALUE_CANDIDATES)
    indicator_col = find_first_column(raw.columns, INDICATOR_CANDIDATES)
    official_power = None

    if value_col is not None and indicator_col is not None and value_col != indicator_col:
        df = raw.copy()
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
        df = df.dropna(subset=[country_col, indicator_col, value_col]).copy()
        df = choose_latest_if_time(df, [country_col, indicator_col], value_col)
        long = df[[country_col, indicator_col, value_col]].copy()
        long = long.rename(columns={country_col: "candidate_id", indicator_col: "raw_criterion", value_col: "raw_value"})
        long["candidate_id"] = long["candidate_id"].astype(str).str.strip()
        long["raw_criterion"] = long["raw_criterion"].astype(str).str.strip().map(lambda x: canonical_measure_name(x) or x)
        write_csv(long, proc_dir / "lowy_long_raw.csv")
        X_raw = long.pivot_table(index="candidate_id", columns="raw_criterion", values="raw_value", aggfunc="mean")
    else:
        candidates = raw[country_col].astype(str).str.strip()
        numeric_cols = []
        for col in raw.columns:
            if col == country_col or is_metadata_column(col):
                continue
            vals = pd.to_numeric(raw[col], errors="coerce")
            if vals.notna().sum() >= max(3, int(0.3 * len(raw))):
                numeric_cols.append(col)
        if not numeric_cols:
            raise ValueError("No numeric criterion columns found in wide-format data.")
        X_raw = raw[numeric_cols].apply(pd.to_numeric, errors="coerce")
        rename = {c: (canonical_measure_name(c) or c) for c in X_raw.columns}
        X_raw = X_raw.rename(columns=rename)
        X_raw.index = candidates
        X_raw.index.name = "candidate_id"
        long = X_raw.reset_index().melt(id_vars="candidate_id", var_name="raw_criterion", value_name="raw_value")
        write_csv(long, proc_dir / "lowy_long_raw.csv")

    if "Comprehensive power" in X_raw.columns:
        official_power = X_raw["Comprehensive power"].copy()
        X_raw = X_raw.drop(columns=["Comprehensive power"])
    return X_raw, official_power


def preprocess_dataset(raw_csv: Path, output_dir: Path, eps_shift: float = 1e-4) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare 27 × 8 Lowy measure matrix.

    Lowy measure scores are already distance-to-frontier scores on a 0--100 scale.
    To preserve the meaning of official weights, this function divides scores by 100,
    rather than re-min-max-normalizing across countries.
    """
    proc_dir = ensure_dir(output_dir / "data" / "processed")
    raw = read_csv_flexible(str(raw_csv))
    raw.columns = [str(c).strip() for c in raw.columns]
    write_csv(raw, proc_dir / "raw_copy.csv")

    X_raw, official_power = _wide_or_long_to_raw_matrix(raw, proc_dir)
    X_raw = X_raw[~X_raw.index.astype(str).str.lower().str.contains("average|total", regex=True)].copy()
    X_raw = X_raw.dropna(axis=1, how="all").dropna(axis=0, how="all")

    missing = [c for c in LOWY_MEASURES if c not in X_raw.columns]
    if missing:
        raise ValueError(
            "The raw data does not contain all eight Lowy measures. Missing: "
            f"{missing}. Available columns: {list(X_raw.columns)}"
        )

    X_raw = X_raw[LOWY_MEASURES].apply(pd.to_numeric, errors="coerce")
    # Impute rare missing values with column means.
    X_raw = X_raw.apply(lambda s: s.fillna(s.mean()), axis=0)

    # Lowy scores are 0--100; divide by 100 to get 0--1. Do not re-normalize.
    X_model = X_raw / 100.0 + eps_shift
    X_model.index.name = "candidate_id"
    # Keep official Lowy ranking order if comprehensive power is available; otherwise sort naturally.
    if official_power is not None:
        official_power = pd.to_numeric(official_power, errors="coerce")
        order = official_power.sort_values(ascending=False).index.tolist()
        order = [x for x in order if x in X_model.index] + [x for x in X_model.index if x not in order]
        X_model = X_model.loc[order]
        official_df = pd.DataFrame({
            "candidate_id": official_power.index,
            "official_comprehensive_power_raw": official_power.values,
            "official_comprehensive_power_scaled": official_power.values / 100.0,
        })
        write_csv(official_df, proc_dir / "official_comprehensive_power_scores.csv")
    else:
        X_model = X_model.loc[sorted(X_model.index, key=natural_key)]

    X_model_reset = X_model.reset_index()
    write_csv(X_model_reset, proc_dir / "processed_lowy_matrix.csv")
    long_model = X_model_reset.melt(id_vars="candidate_id", var_name="criterion_id", value_name="x_value")
    write_csv(long_model, proc_dir / "processed_lowy_long.csv")

    criterion_meta = pd.DataFrame({
        "criterion_id": LOWY_MEASURES,
        "raw_scale": "Lowy distance-to-frontier score, 0--100",
        "model_scale": "raw_score / 100 + eps_shift",
        "official_weight": [LOWY_OFFICIAL_WEIGHTS[c] for c in LOWY_MEASURES],
        "eps_shift": eps_shift,
    })
    write_csv(criterion_meta, proc_dir / "criteria_metadata.csv")

    print(f"[process] Matrix shape: candidates={X_model.shape[0]}, criteria={X_model.shape[1]}")
    print(f"[process] Saved: {proc_dir / 'processed_lowy_matrix.csv'}")
    return X_model, criterion_meta

# ============================================================
# 3. Central decision maker uncertainty set
# ============================================================

@dataclass
class WeightSet:
    criteria: List[str]
    theta0: np.ndarray
    delta: np.ndarray
    gamma: float


def parse_vector_arg(value: Optional[str], criteria: Sequence[str], default: float, normalize: bool) -> np.ndarray:
    m = len(criteria)
    if value is None or str(value).strip().lower() in {"", "none", "equal"}:
        vec = np.ones(m) / m if normalize else np.ones(m) * default
        return vec.astype(float)

    if normalize and str(value).strip().lower() in {"official", "lowy_official", "lowy"}:
        missing = [c for c in criteria if c not in LOWY_OFFICIAL_WEIGHTS]
        if missing:
            raise ValueError(f"Cannot use Lowy official weights because criteria do not match Lowy measures. Missing weights for: {missing}")
        vec = np.array([LOWY_OFFICIAL_WEIGHTS[c] for c in criteria], dtype=float)
        vec = vec / vec.sum()
        return vec.astype(float)

    s = str(value).strip()
    if ":" in s:
        mapping = {}
        for part in s.split(","):
            if not part.strip():
                continue
            k, v = part.split(":", 1)
            mapping[k.strip()] = float(v)
        vec = np.array([mapping.get(c, default) for c in criteria], dtype=float)
    elif "," in s:
        vals = [float(x.strip()) for x in s.split(",") if x.strip()]
        if len(vals) != m:
            raise ValueError(f"Vector length {len(vals)} does not match number of criteria {m}.")
        vec = np.array(vals, dtype=float)
    else:
        vec = np.ones(m) * float(s)

    if normalize:
        total = vec.sum()
        if total <= 0:
            raise ValueError("theta0 must have positive sum.")
        vec = vec / total
    return vec.astype(float)


def build_weight_set(
    criteria: Sequence[str],
    output_dir: Path,
    theta0_arg: Optional[str] = "equal",
    delta_arg: Optional[str] = "0.10",
    gamma: float = 1.0,
    n_samples: int = 100,
) -> WeightSet:
    ws_dir = ensure_dir(output_dir / "outputs" / "weight_set")
    criteria = list(criteria)
    theta0 = parse_vector_arg(theta0_arg, criteria, default=1.0 / len(criteria), normalize=True)
    delta = parse_vector_arg(delta_arg, criteria, default=0.10, normalize=False)
    ws = WeightSet(criteria=criteria, theta0=theta0, delta=delta, gamma=float(gamma))

    df = pd.DataFrame({
        "criterion_id": criteria,
        "theta0": theta0,
        "delta": delta,
        "gamma_theta": gamma,
        "set_type": "budget_L1_around_nominal_weight",
    })
    write_csv(df, ws_dir / "cdm_weight_set_definition.csv")

    samples = generate_weight_samples(ws, n_samples=n_samples)
    write_csv(samples, ws_dir / "cdm_weight_samples.csv")
    print(f"[weight] Saved CDM weight set definition: {ws_dir / 'cdm_weight_set_definition.csv'}")
    return ws


def budget_constraints_theta_s(ws: WeightSet) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[float, Optional[float]]]]:
    """LP constraints for variables [theta_1..theta_M, s_1..s_M]."""
    m = len(ws.criteria)
    n = 2 * m
    A_eq = np.zeros((1, n))
    A_eq[0, :m] = 1.0
    b_eq = np.array([1.0])

    A_ub = []
    b_ub = []
    # sum s <= gamma
    row = np.zeros(n)
    row[m:2*m] = 1.0
    A_ub.append(row)
    b_ub.append(ws.gamma)

    for j in range(m):
        # theta_j - theta0_j <= delta_j s_j
        row = np.zeros(n)
        row[j] = 1.0
        row[m + j] = -ws.delta[j]
        A_ub.append(row)
        b_ub.append(ws.theta0[j])

        # theta0_j - theta_j <= delta_j s_j -> -theta_j - delta_j s_j <= -theta0_j
        row = np.zeros(n)
        row[j] = -1.0
        row[m + j] = -ws.delta[j]
        A_ub.append(row)
        b_ub.append(-ws.theta0[j])

    bounds = [(0.0, None)] * m + [(0.0, 1.0)] * m
    return np.array(A_ub), np.array(b_ub), A_eq, b_eq, bounds


def solve_linear_over_weight_set(c: np.ndarray, ws: WeightSet, maximize: bool = True) -> Tuple[float, np.ndarray, bool, str]:
    m = len(ws.criteria)
    A_ub, b_ub, A_eq, b_eq, bounds = budget_constraints_theta_s(ws)
    obj = np.zeros(2 * m)
    obj[:m] = -c if maximize else c
    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        return np.nan, np.full(m, np.nan), False, res.message
    theta = res.x[:m]
    val = float(c @ theta)
    return val, theta, True, res.message


def generate_weight_samples(ws: WeightSet, n_samples: int = 100) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(20260708)
    rows.append({"sample_id": "theta0", **{c: float(v) for c, v in zip(ws.criteria, ws.theta0)}})
    for k in range(n_samples):
        direction = rng.normal(size=len(ws.criteria))
        val, theta, ok, _ = solve_linear_over_weight_set(direction, ws, maximize=True)
        if ok:
            rows.append({"sample_id": f"support_max_{k+1}", **{c: float(v) for c, v in zip(ws.criteria, theta)}})
        direction = -direction
        val, theta, ok, _ = solve_linear_over_weight_set(direction, ws, maximize=True)
        if ok:
            rows.append({"sample_id": f"support_min_{k+1}", **{c: float(v) for c, v in zip(ws.criteria, theta)}})
    return pd.DataFrame(rows)


# ============================================================
# LP formulations for ratio models under budget set
# ============================================================


def budget_scaled_constraints(ws: WeightSet, n_vars: int, mu_slice: slice, q_slice: slice, tau_idx: int):
    """Return A_ub, b_ub rows for scaled budget constraints.

    Variables contain mu, q, tau; theta = mu/tau and s = q/tau.
    """
    m = len(ws.criteria)
    A_ub = []
    b_ub = []

    # sum q <= gamma * tau
    row = np.zeros(n_vars)
    row[q_slice] = 1.0
    row[tau_idx] = -ws.gamma
    A_ub.append(row)
    b_ub.append(0.0)

    for j in range(m):
        # mu_j - tau*theta0_j <= delta_j q_j
        row = np.zeros(n_vars)
        row[mu_slice.start + j] = 1.0
        row[q_slice.start + j] = -ws.delta[j]
        row[tau_idx] = -ws.theta0[j]
        A_ub.append(row)
        b_ub.append(0.0)

        # tau*theta0_j - mu_j <= delta_j q_j
        row = np.zeros(n_vars)
        row[mu_slice.start + j] = -1.0
        row[q_slice.start + j] = -ws.delta[j]
        row[tau_idx] = ws.theta0[j]
        A_ub.append(row)
        b_ub.append(0.0)

        # q_j <= tau
        row = np.zeros(n_vars)
        row[q_slice.start + j] = 1.0
        row[tau_idx] = -1.0
        A_ub.append(row)
        b_ub.append(0.0)

    return A_ub, b_ub


def solve_bod_lp(X: np.ndarray, i: int, ws: WeightSet, limited: bool = True) -> Dict:
    m = X.shape[1]
    n = 2 * m + 1
    mu_slice = slice(0, m)
    q_slice = slice(m, 2*m)
    tau_idx = 2*m

    c = np.zeros(n)
    c[:m] = -X[i]

    A_ub = []
    b_ub = []
    # denominator constraints: mu^T x_l <= 1
    for l in range(X.shape[0]):
        row = np.zeros(n)
        row[:m] = X[l]
        A_ub.append(row)
        b_ub.append(1.0)

    if limited:
        rows, bs = budget_scaled_constraints(ws, n, mu_slice, q_slice, tau_idx)
        A_ub.extend(rows)
        b_ub.extend(bs)

    A_eq = []
    b_eq = []
    row = np.zeros(n)
    row[:m] = 1.0
    row[tau_idx] = -1.0
    A_eq.append(row)
    b_eq.append(0.0)

    bounds = [(0.0, None)] * n
    # For free BoD, q variables are unused but harmless; keep them at zero.
    if not limited:
        bounds = [(0.0, None)] * m + [(0.0, 0.0)] * m + [(0.0, None)]

    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    if not res.success:
        return {"value": np.nan, "theta": None, "status": res.message, "tau": np.nan}
    mu = res.x[:m]
    tau = res.x[tau_idx]
    theta = mu / tau if tau > EPS else np.full(m, np.nan)
    val = float(X[i] @ mu)
    val = max(0.0, min(1.0 + 1e-7, val))
    return {"value": val, "theta": theta, "status": "optimal", "tau": float(tau)}


def solve_pairwise_ratio_lp(X: np.ndarray, i: int, k: int, ws: WeightSet, maximize: bool, limited: bool = True) -> Dict:
    """Solve max/min theta^T x_i / theta^T x_k under budget set.

    Charnes-Cooper: mu = tau theta, tau = 1/(theta^T x_k), so mu^T x_k = 1.
    """
    m = X.shape[1]
    n = 2 * m + 1
    mu_slice = slice(0, m)
    q_slice = slice(m, 2*m)
    tau_idx = 2*m

    c = np.zeros(n)
    c[:m] = -X[i] if maximize else X[i]

    A_ub = []
    b_ub = []
    if limited:
        rows, bs = budget_scaled_constraints(ws, n, mu_slice, q_slice, tau_idx)
        A_ub.extend(rows)
        b_ub.extend(bs)

    A_eq = []
    b_eq = []
    row = np.zeros(n)
    row[:m] = X[k]
    A_eq.append(row)
    b_eq.append(1.0)

    row = np.zeros(n)
    row[:m] = 1.0
    row[tau_idx] = -1.0
    A_eq.append(row)
    b_eq.append(0.0)

    bounds = [(0.0, None)] * n
    if not limited:
        bounds = [(0.0, None)] * m + [(0.0, 0.0)] * m + [(0.0, None)]

    res = linprog(c, A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                  A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    if not res.success:
        return {"value": np.nan, "theta": None, "status": res.message, "tau": np.nan}
    mu = res.x[:m]
    tau = res.x[tau_idx]
    theta = mu / tau if tau > EPS else np.full(m, np.nan)
    val = float(X[i] @ mu)
    return {"value": val, "theta": theta, "status": "optimal", "tau": float(tau)}


# ============================================================
# 4. Absolute advantage
# ============================================================


def compute_absolute_advantage(X_df: pd.DataFrame, ws: WeightSet, output_dir: Path) -> pd.DataFrame:
    out_dir = ensure_dir(output_dir / "outputs" / "absolute_advantage")
    X = X_df.to_numpy(dtype=float)
    rows = []
    theta_rows = []
    for idx, cand in enumerate(X_df.index):
        val, theta, ok, status = solve_linear_over_weight_set(X[idx], ws, maximize=True)
        nominal = float(ws.theta0 @ X[idx])
        rows.append({
            "candidate_id": cand,
            "nominal_score": nominal,
            "absolute_advantage_score": val,
            "absolute_gain": val - nominal if ok else np.nan,
            "status": "optimal" if ok else status,
            "theta_absolute": json_dumps({c: float(v) for c, v in zip(ws.criteria, theta)}) if ok else None,
        })
        if ok:
            for c, v in zip(ws.criteria, theta):
                theta_rows.append({"candidate_id": cand, "criterion_id": c, "theta_absolute": float(v)})
    df = pd.DataFrame(rows)
    df["rank_absolute"] = df["absolute_advantage_score"].rank(ascending=False, method="min")
    df["rank_nominal"] = df["nominal_score"].rank(ascending=False, method="min")
    write_csv(df, out_dir / "absolute_advantage_results.csv")
    write_csv(pd.DataFrame(theta_rows), out_dir / "absolute_advantage_weights_long.csv")
    print(f"[absolute] Saved: {out_dir / 'absolute_advantage_results.csv'}")
    return df


# ============================================================
# 5. Relative advantage: pairwise and BoD
# ============================================================


def compute_pairwise_relative_advantage(X_df: pd.DataFrame, ws: WeightSet, output_dir: Path) -> pd.DataFrame:
    out_dir = ensure_dir(output_dir / "outputs" / "relative_advantage")
    X = X_df.to_numpy(dtype=float)
    cands = list(X_df.index)
    rows = []
    for i, ci in enumerate(cands):
        for k, ck in enumerate(cands):
            sol = solve_pairwise_ratio_lp(X, i, k, ws, maximize=True, limited=True)
            theta = sol["theta"]
            rows.append({
                "candidate_id": ci,
                "benchmark_id": ck,
                "rho_pairwise_plus": sol["value"],
                "status": sol["status"],
                "theta_pairwise_plus": json_dumps({c: float(v) for c, v in zip(ws.criteria, theta)}) if theta is not None else None,
            })
    pair_df = pd.DataFrame(rows)
    write_csv(pair_df, out_dir / "pairwise_relative_advantage_results.csv")

    # Single-opponent upper bound for multi-competitor BoD.
    ub_rows = []
    for ci, sub in pair_df.groupby("candidate_id"):
        sub2 = sub[sub["benchmark_id"] != ci]
        vals = sub2["rho_pairwise_plus"].dropna()
        U_pair = min(1.0, float(vals.min())) if len(vals) else np.nan
        binding = sub2.loc[sub2["rho_pairwise_plus"].idxmin(), "benchmark_id"] if len(vals) else None
        ub_rows.append({"candidate_id": ci, "U_pairwise_upper_bound": U_pair, "binding_pairwise_benchmark": binding})
    ub_df = pd.DataFrame(ub_rows)
    write_csv(ub_df, out_dir / "pairwise_upper_bound_results.csv")
    print(f"[relative-pairwise] Saved: {out_dir / 'pairwise_relative_advantage_results.csv'}")
    return pair_df


def compute_bod_relative_advantage(X_df: pd.DataFrame, ws: WeightSet, output_dir: Path, limited: bool = True, filename_prefix: str = "limited") -> pd.DataFrame:
    out_dir = ensure_dir(output_dir / "outputs" / "relative_advantage")
    X = X_df.to_numpy(dtype=float)
    rows = []
    theta_rows = []
    for i, cand in enumerate(X_df.index):
        sol = solve_bod_lp(X, i, ws, limited=limited)
        theta = sol["theta"]
        rows.append({
            "candidate_id": cand,
            "B_optimistic": sol["value"],
            "BoD_status": sol["status"],
            "BoD_tau": sol["tau"],
            "theta_plus": json_dumps({c: float(v) for c, v in zip(ws.criteria, theta)}) if theta is not None else None,
            "BoD_type": "limited_budget" if limited else "free_simplex",
        })
        if theta is not None:
            for c, v in zip(ws.criteria, theta):
                theta_rows.append({"candidate_id": cand, "criterion_id": c, f"theta_plus_{filename_prefix}": float(v)})
    df = pd.DataFrame(rows)
    df["rank_B"] = df["B_optimistic"].rank(ascending=False, method="min")
    write_csv(df, out_dir / f"{filename_prefix}_bod_relative_advantage_results.csv")
    write_csv(pd.DataFrame(theta_rows), out_dir / f"{filename_prefix}_bod_weights_long.csv")
    print(f"[BoD] Saved: {out_dir / f'{filename_prefix}_bod_relative_advantage_results.csv'}")
    return df


# ============================================================
# 6. Relative robustness: RR
# ============================================================


def compute_relative_robustness(X_df: pd.DataFrame, ws: WeightSet, output_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = ensure_dir(output_dir / "outputs" / "relative_robustness")
    X = X_df.to_numpy(dtype=float)
    cands = list(X_df.index)
    pair_rows = []
    theta_rows = []
    best_rows = []

    for i, ci in enumerate(cands):
        current = []
        for k, ck in enumerate(cands):
            sol = solve_pairwise_ratio_lp(X, i, k, ws, maximize=False, limited=True)
            theta = sol["theta"]
            row = {
                "candidate_id": ci,
                "benchmark_id": ck,
                "rho_pairwise_minus": sol["value"],
                "status": sol["status"],
                "theta_minus_pairwise": json_dumps({c: float(v) for c, v in zip(ws.criteria, theta)}) if theta is not None else None,
            }
            pair_rows.append(row)
            current.append(row)

        cur_df = pd.DataFrame(current)
        # choose minimum rho across benchmarks
        valid = cur_df.dropna(subset=["rho_pairwise_minus"])
        if len(valid) == 0:
            best_rows.append({
                "candidate_id": ci,
                "R_robust": np.nan,
                "worst_benchmark": None,
                "RR_status": "all_pairwise_failed",
                "theta_minus": None,
            })
            continue
        idx_min = valid["rho_pairwise_minus"].idxmin()
        worst = valid.loc[idx_min]
        theta_json = worst["theta_minus_pairwise"]
        best_rows.append({
            "candidate_id": ci,
            "R_robust": float(worst["rho_pairwise_minus"]),
            "worst_benchmark": worst["benchmark_id"],
            "RR_status": worst["status"],
            "theta_minus": theta_json,
        })
        if theta_json:
            theta_dict = json.loads(theta_json)
            for crit, val in theta_dict.items():
                theta_rows.append({"candidate_id": ci, "criterion_id": crit, "theta_minus": float(val)})

    pair_df = pd.DataFrame(pair_rows)
    rr_df = pd.DataFrame(best_rows)
    rr_df["rank_R"] = rr_df["R_robust"].rank(ascending=False, method="min")
    write_csv(pair_df, out_dir / "relative_robust_pairwise_results.csv")
    write_csv(rr_df, out_dir / "relative_robust_results.csv")
    write_csv(pd.DataFrame(theta_rows), out_dir / "relative_robust_weights_long.csv")
    print(f"[RR] Saved: {out_dir / 'relative_robust_results.csv'}")
    return rr_df, pair_df


# ============================================================
# 7. Frontier layering
# ============================================================


def assign_pareto_layers(df: pd.DataFrame, b_col: str = "B_optimistic", r_col: str = "R_robust") -> pd.DataFrame:
    out = df.copy()
    out["frontier_layer"] = np.nan
    remaining = list(out.index)
    layer = 1
    while remaining:
        front = []
        for idx in remaining:
            bi, ri = out.loc[idx, b_col], out.loc[idx, r_col]
            dominated = False
            for jdx in remaining:
                if jdx == idx:
                    continue
                bj, rj = out.loc[jdx, b_col], out.loc[jdx, r_col]
                if (bj >= bi and rj >= ri and (bj > bi or rj > ri)):
                    dominated = True
                    break
            if not dominated:
                front.append(idx)
        out.loc[front, "frontier_layer"] = layer
        remaining = [idx for idx in remaining if idx not in front]
        layer += 1
    out["frontier_layer"] = out["frontier_layer"].astype(int)
    return out


def compute_frontier_layers(
    X_df: pd.DataFrame,
    abs_df: pd.DataFrame,
    bod_df: pd.DataFrame,
    rr_df: pd.DataFrame,
    pair_ub_df: Optional[pd.DataFrame],
    output_dir: Path,
) -> pd.DataFrame:
    out_dir = ensure_dir(output_dir / "outputs" / "frontier_layers")
    df = bod_df.merge(rr_df, on="candidate_id", how="left")
    df = df.merge(abs_df[["candidate_id", "nominal_score", "absolute_advantage_score", "absolute_gain", "rank_nominal", "rank_absolute"]], on="candidate_id", how="left")
    if pair_ub_df is not None:
        df = df.merge(pair_ub_df, on="candidate_id", how="left")
        df["SG_gap"] = df["U_pairwise_upper_bound"] - df["B_optimistic"]
    df["BR_gap"] = df["B_optimistic"] - df["R_robust"]
    df["joint_BR_score"] = 0.5 * df["B_optimistic"] + 0.5 * df["R_robust"]
    df = assign_pareto_layers(df)
    df["rank_joint_BR"] = df["joint_BR_score"].rank(ascending=False, method="min")
    df = df.sort_values(["frontier_layer", "R_robust", "B_optimistic"], ascending=[True, False, False])
    write_csv(df, out_dir / "frontier_layer_results.csv")
    print(f"[layers] Saved: {out_dir / 'frontier_layer_results.csv'}")
    return df


# ============================================================
# 8. Plotting
# ============================================================


def plot_all_results(layer_df: pd.DataFrame, X_df: pd.DataFrame, output_dir: Path, top_n: int = 15) -> None:
    import matplotlib.pyplot as plt
    setup_chinese_font()
    fig_dir = ensure_dir(output_dir / "outputs" / "figures")

    # Figure 1: BoD-RR scatter with frontier layers.
    plt.figure(figsize=(8.4, 7.2))
    for layer, sub in layer_df.groupby("frontier_layer", sort=True):
        plt.scatter(sub["R_robust"], sub["B_optimistic"], s=70, alpha=0.88, label=f"L{int(layer)}")
    # annotate top layers and some extremes
    ann = layer_df.sort_values(["frontier_layer", "joint_BR_score"], ascending=[True, False]).head(min(top_n, len(layer_df)))
    for _, row in ann.iterrows():
        plt.annotate(str(row["candidate_id"]), (row["R_robust"], row["B_optimistic"]), xytext=(4, 4), textcoords="offset points", fontsize=8.5)
    plt.xlabel(r"RR 保守鲁棒得分 $S_i^{\mathrm{RR}}$")
    plt.ylabel(r"BoD 乐观优势得分 $S_i^{\mathrm{BoD}}$")
    plt.title("BoD--RR 优势--鲁棒二维表现图")
    plt.xlim(max(0, layer_df["R_robust"].min() - 0.05), 1.03)
    plt.ylim(max(0, layer_df["B_optimistic"].min() - 0.05), 1.03)
    plt.grid(alpha=0.3, linestyle="--")
    plt.legend(frameon=False, ncol=min(5, layer_df["frontier_layer"].nunique()))
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_BR_scatter_frontier.png", dpi=300)
    plt.savefig(fig_dir / "fig1_BR_scatter_frontier.pdf", bbox_inches="tight")
    plt.close()

    # Figure 2: top gap bars.
    gap = layer_df.sort_values("BR_gap", ascending=False).head(min(top_n, len(layer_df))).iloc[::-1]
    plt.figure(figsize=(8.8, 6.2))
    plt.barh(gap["candidate_id"].astype(str), gap["BR_gap"])
    plt.xlabel(r"乐观--保守差距 $S_i^{\mathrm{BoD}}-S_i^{\mathrm{RR}}$")
    plt.ylabel("候选方案")
    plt.title("权重敏感性最大的候选方案")
    plt.grid(axis="x", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_top_BR_gap.png", dpi=300)
    plt.savefig(fig_dir / "fig2_top_BR_gap.pdf", bbox_inches="tight")
    plt.close()

    # Figure 3: nominal vs absolute advantage.
    top_abs = layer_df.sort_values("absolute_advantage_score", ascending=False).head(min(top_n, len(layer_df))).copy()
    top_abs = top_abs.sort_values("absolute_advantage_score")
    y = np.arange(len(top_abs))
    plt.figure(figsize=(9.2, 6.4))
    plt.barh(y - 0.18, top_abs["nominal_score"], height=0.36, label="名义权重得分")
    plt.barh(y + 0.18, top_abs["absolute_advantage_score"], height=0.36, label="绝对优势得分")
    plt.yticks(y, top_abs["candidate_id"].astype(str))
    plt.xlabel("综合得分")
    plt.title("名义得分与候选者绝对优势得分比较")
    plt.grid(axis="x", alpha=0.3, linestyle="--")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_nominal_vs_absolute.png", dpi=300)
    plt.savefig(fig_dir / "fig3_nominal_vs_absolute.pdf", bbox_inches="tight")
    plt.close()

    # Figure 4: frontier layer counts.
    counts = layer_df["frontier_layer"].value_counts().sort_index()
    plt.figure(figsize=(7.2, 5.0))
    plt.bar([f"L{int(i)}" for i in counts.index], counts.values)
    plt.xlabel("优势--鲁棒前沿层级")
    plt.ylabel("候选方案数量")
    plt.title("前沿层级分布")
    plt.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_frontier_layer_counts.png", dpi=300)
    plt.savefig(fig_dir / "fig4_frontier_layer_counts.pdf", bbox_inches="tight")
    plt.close()

    print(f"[plots] Saved figures to: {fig_dir}")


# ============================================================
# 9. Sensitivity analysis for Gamma_theta
# ============================================================


def run_sensitivity_analysis(
    X_df: pd.DataFrame,
    theta0_arg: Optional[str],
    delta_arg: Optional[str],
    gammas: Sequence[float],
    output_dir: Path,
) -> pd.DataFrame:
    sens_dir = ensure_dir(output_dir / "outputs" / "sensitivity")
    all_rows = []
    for gamma in gammas:
        print(f"[sensitivity] Gamma_theta={gamma}")
        ws = build_weight_set(X_df.columns, output_dir, theta0_arg=theta0_arg, delta_arg=delta_arg, gamma=float(gamma), n_samples=20)
        abs_df = compute_absolute_advantage(X_df, ws, output_dir)
        pair_plus = compute_pairwise_relative_advantage(X_df, ws, output_dir)
        pair_ub_path = output_dir / "outputs" / "relative_advantage" / "pairwise_upper_bound_results.csv"
        pair_ub = pd.read_csv(pair_ub_path)
        bod_df = compute_bod_relative_advantage(X_df, ws, output_dir, limited=True, filename_prefix=f"gamma_{str(gamma).replace('.', '_')}_limited")
        rr_df, _ = compute_relative_robustness(X_df, ws, output_dir)
        layer_df = compute_frontier_layers(X_df, abs_df, bod_df, rr_df, pair_ub, output_dir)
        layer_df["gamma_theta"] = gamma
        all_rows.append(layer_df)
    all_df = pd.concat(all_rows, ignore_index=True, sort=False)
    write_csv(all_df, sens_dir / "sensitivity_all_results.csv")
    plot_sensitivity(all_df, sens_dir)
    print(f"[sensitivity] Saved: {sens_dir / 'sensitivity_all_results.csv'}")
    return all_df


def plot_sensitivity(all_df: pd.DataFrame, sens_dir: Path, max_candidates_for_curves: int = 12) -> None:
    import matplotlib.pyplot as plt
    setup_chinese_font()
    fig_dir = ensure_dir(sens_dir / "figures")

    # Select candidates that appear early in any layer or have high joint score.
    score = all_df.groupby("candidate_id").agg(
        min_layer=("frontier_layer", "min"),
        mean_joint=("joint_BR_score", "mean"),
    ).sort_values(["min_layer", "mean_joint"], ascending=[True, False])
    selected = list(score.head(min(max_candidates_for_curves, len(score))).index)
    sub_all = all_df[all_df["candidate_id"].isin(selected)].copy()

    # Figure S1: B and R curves.
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6), sharex=True)
    for cand, sub in sub_all.groupby("candidate_id"):
        sub = sub.sort_values("gamma_theta")
        axes[0].plot(sub["gamma_theta"], sub["B_optimistic"], marker="o", linewidth=1.5, markersize=4, label=str(cand))
        axes[1].plot(sub["gamma_theta"], sub["R_robust"], marker="o", linewidth=1.5, markersize=4, label=str(cand))
    axes[0].set_xlabel(r"CDM 权重预算 $\Gamma_{\theta}$")
    axes[0].set_ylabel(r"BoD 乐观优势得分")
    axes[0].set_title(r"$S_i^{\mathrm{BoD}}$ 对 $\Gamma_{\theta}$ 的敏感性")
    axes[1].set_xlabel(r"CDM 权重预算 $\Gamma_{\theta}$")
    axes[1].set_ylabel(r"RR 保守鲁棒得分")
    axes[1].set_title(r"$S_i^{\mathrm{RR}}$ 对 $\Gamma_{\theta}$ 的敏感性")
    for ax in axes:
        ax.grid(alpha=0.3, linestyle="--")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(6, len(labels)), frameon=False)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(fig_dir / "figS1_B_R_score_curves_gamma.png", dpi=300)
    fig.savefig(fig_dir / "figS1_B_R_score_curves_gamma.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure S2: BR trajectory.
    plt.figure(figsize=(8.4, 7.2))
    for cand, sub in sub_all.groupby("candidate_id"):
        sub = sub.sort_values("gamma_theta")
        plt.plot(sub["R_robust"], sub["B_optimistic"], marker="o", linewidth=1.6, markersize=4, alpha=0.85)
        last = sub.iloc[-1]
        plt.annotate(str(cand), (last["R_robust"], last["B_optimistic"]), xytext=(4, 4), textcoords="offset points", fontsize=8.5)
    plt.xlabel(r"RR 保守鲁棒得分 $S_i^{\mathrm{RR}}$")
    plt.ylabel(r"BoD 乐观优势得分 $S_i^{\mathrm{BoD}}$")
    plt.title(r"BoD--RR 轨迹图：$\Gamma_{\theta}$ 变化")
    plt.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(fig_dir / "figS2_BR_trajectory_gamma.png", dpi=300)
    plt.savefig(fig_dir / "figS2_BR_trajectory_gamma.pdf", bbox_inches="tight")
    plt.close()

    # Figure S3: layer heatmap.
    pivot = all_df.pivot_table(index="candidate_id", columns="gamma_theta", values="frontier_layer", aggfunc="first")
    order = score.index.tolist()
    pivot = pivot.loc[order]
    plt.figure(figsize=(8.5, max(5, 0.25 * len(pivot))))
    plt.imshow(pivot.values, aspect="auto")
    plt.xticks(np.arange(len(pivot.columns)), [str(c) for c in pivot.columns])
    plt.yticks(np.arange(len(pivot.index)), pivot.index.astype(str))
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if pd.notna(val):
                plt.text(j, i, f"L{int(val)}", ha="center", va="center", fontsize=8)
    plt.xlabel(r"CDM 权重预算 $\Gamma_{\theta}$")
    plt.ylabel("候选方案")
    plt.title("不同权重预算下的前沿层级变化")
    plt.colorbar(label="Frontier layer")
    plt.tight_layout()
    plt.savefig(fig_dir / "figS3_frontier_layer_heatmap_gamma.png", dpi=300)
    plt.savefig(fig_dir / "figS3_frontier_layer_heatmap_gamma.pdf", bbox_inches="tight")
    plt.close()


# ============================================================
# 10. Comparison analysis
# ============================================================


def compute_rank(series: pd.Series, ascending: bool = False) -> pd.Series:
    return series.rank(ascending=ascending, method="min")


def top_k_overlap(rank_a: pd.Series, rank_b: pd.Series, k: int) -> float:
    a = set(rank_a[rank_a <= k].index)
    b = set(rank_b[rank_b <= k].index)
    return len(a & b) / max(1, k)


def run_comparison_analysis(
    X_df: pd.DataFrame,
    ws: WeightSet,
    layer_df: pd.DataFrame,
    free_bod_df: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    comp_dir = ensure_dir(output_dir / "outputs" / "comparison")
    candidates = list(X_df.index)
    equal_theta = np.ones(X_df.shape[1]) / X_df.shape[1]
    equal_score = X_df.to_numpy(dtype=float) @ equal_theta
    nominal_score = X_df.to_numpy(dtype=float) @ ws.theta0

    comp = pd.DataFrame({
        "candidate_id": candidates,
        "equal_weight_score": equal_score,
        "nominal_score_recomputed": nominal_score,
    })
    comp = comp.merge(layer_df[[
        "candidate_id", "B_optimistic", "R_robust", "BR_gap", "joint_BR_score",
        "frontier_layer", "U_pairwise_upper_bound", "SG_gap",
    ]], on="candidate_id", how="left")
    comp = comp.merge(free_bod_df[["candidate_id", "B_optimistic"]].rename(columns={"B_optimistic": "B_free"}), on="candidate_id", how="left")
    comp["free_minus_limited_B"] = comp["B_free"] - comp["B_optimistic"]

    for col in ["equal_weight_score", "nominal_score_recomputed", "B_optimistic", "R_robust", "joint_BR_score", "B_free", "U_pairwise_upper_bound"]:
        comp[f"rank_{col}"] = compute_rank(comp[col], ascending=False)

    write_csv(comp.sort_values(["frontier_layer", "rank_joint_BR_score"]), comp_dir / "comparison_scores_and_ranks.csv")

    methods = {
        "equal_weight": "rank_equal_weight_score",
        "nominal_weight": "rank_nominal_score_recomputed",
        "limited_BoD": "rank_B_optimistic",
        "RR": "rank_R_robust",
        "joint_BR": "rank_joint_BR_score",
        "free_BoD": "rank_B_free",
        "pairwise_upper": "rank_U_pairwise_upper_bound",
    }
    rows = []
    ref = comp.set_index("candidate_id")["rank_joint_BR_score"]
    for name, rank_col in methods.items():
        s = comp.set_index("candidate_id")[rank_col]
        common = ref.dropna().index.intersection(s.dropna().index)
        if len(common) >= 3:
            sp = spearmanr(ref.loc[common], s.loc[common]).correlation
            kt = kendalltau(ref.loc[common], s.loc[common]).correlation
        else:
            sp, kt = np.nan, np.nan
        rows.append({
            "method": name,
            "reference": "joint_BR",
            "spearman_rank_corr": sp,
            "kendall_rank_corr": kt,
            "top5_overlap": top_k_overlap(ref.loc[common], s.loc[common], min(5, len(common))) if len(common) else np.nan,
            "top10_overlap": top_k_overlap(ref.loc[common], s.loc[common], min(10, len(common))) if len(common) else np.nan,
        })
    corr_df = pd.DataFrame(rows)
    write_csv(corr_df, comp_dir / "comparison_rank_correlations.csv")

    # Methodological diagnostic tables.
    freedom = comp.sort_values("free_minus_limited_B", ascending=False).head(20)
    write_csv(freedom, comp_dir / "comparison_free_bod_premium_top20.csv")
    sg_gap = comp.sort_values("SG_gap", ascending=False).head(20)
    write_csv(sg_gap, comp_dir / "comparison_specialization_generalization_gap_top20.csv")

    plot_comparison(comp, corr_df, comp_dir)
    print(f"[comparison] Saved comparison outputs to: {comp_dir}")
    return comp


def plot_comparison(comp: pd.DataFrame, corr_df: pd.DataFrame, comp_dir: Path) -> None:
    import matplotlib.pyplot as plt
    setup_chinese_font()
    fig_dir = ensure_dir(comp_dir / "figures")

    # Freedom premium bar.
    top = comp.sort_values("free_minus_limited_B", ascending=False).head(min(15, len(comp))).iloc[::-1]
    plt.figure(figsize=(8.8, 6.2))
    plt.barh(top["candidate_id"].astype(str), top["free_minus_limited_B"])
    plt.xlabel("完全自由 BoD - 有限 BoD")
    plt.ylabel("候选方案")
    plt.title("完全自由权重带来的乐观溢价")
    plt.grid(axis="x", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(fig_dir / "figC1_free_bod_premium.png", dpi=300)
    plt.savefig(fig_dir / "figC1_free_bod_premium.pdf", bbox_inches="tight")
    plt.close()

    # Rank correlation bars.
    cdf = corr_df.dropna(subset=["spearman_rank_corr"]).copy()
    plt.figure(figsize=(8.2, 5.2))
    plt.bar(cdf["method"], cdf["spearman_rank_corr"])
    plt.ylabel("Spearman rank correlation with joint BR")
    plt.xlabel("对比方法")
    plt.title("不同评价方法与 BoD--RR 折中排序的一致性")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(fig_dir / "figC2_rank_correlation.png", dpi=300)
    plt.savefig(fig_dir / "figC2_rank_correlation.pdf", bbox_inches="tight")
    plt.close()

    # Equal score vs RR scatter.
    plt.figure(figsize=(7.4, 6.2))
    plt.scatter(comp["equal_weight_score"], comp["R_robust"], s=58, alpha=0.85)
    for _, row in comp.sort_values("frontier_layer").head(min(12, len(comp))).iterrows():
        plt.annotate(str(row["candidate_id"]), (row["equal_weight_score"], row["R_robust"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    plt.xlabel("等权综合得分")
    plt.ylabel(r"RR 保守鲁棒得分 $S_i^{\mathrm{RR}}$")
    plt.title("固定权重得分与保守鲁棒表现的差异")
    plt.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(fig_dir / "figC3_equal_score_vs_RR.png", dpi=300)
    plt.savefig(fig_dir / "figC3_equal_score_vs_RR.pdf", bbox_inches="tight")
    plt.close()


# ============================================================
# Orchestration
# ============================================================


def run_all(args) -> None:
    output_dir = ensure_dir(args.output_dir)

    raw_csv = download_dataset(output_dir, input_csv=args.input_csv, demo=args.demo, year=args.year)
    X_df, criterion_meta = preprocess_dataset(raw_csv, output_dir, eps_shift=args.eps_shift)

    ws = build_weight_set(
        X_df.columns,
        output_dir,
        theta0_arg=args.theta0,
        delta_arg=args.delta,
        gamma=args.gamma_theta,
        n_samples=args.weight_samples,
    )

    abs_df = compute_absolute_advantage(X_df, ws, output_dir)
    pair_plus = compute_pairwise_relative_advantage(X_df, ws, output_dir)
    pair_ub = pd.read_csv(output_dir / "outputs" / "relative_advantage" / "pairwise_upper_bound_results.csv")
    bod_df = compute_bod_relative_advantage(X_df, ws, output_dir, limited=True, filename_prefix="limited")
    free_bod_df = compute_bod_relative_advantage(X_df, ws, output_dir, limited=False, filename_prefix="free")
    rr_df, rr_pair_df = compute_relative_robustness(X_df, ws, output_dir)
    layer_df = compute_frontier_layers(X_df, abs_df, bod_df, rr_df, pair_ub, output_dir)
    # Keep a baseline copy because sensitivity runs intentionally overwrite working CSVs.
    baseline_name = f"frontier_layer_results_baseline_gamma_{str(args.gamma_theta).replace('.', '_')}.csv"
    write_csv(layer_df, output_dir / "outputs" / "frontier_layers" / baseline_name)
    plot_all_results(layer_df, X_df, output_dir, top_n=args.top_n_labels)

    # sensitivity analysis
    if args.run_sensitivity:
        gammas = [float(x.strip()) for x in args.gamma_grid.split(",") if x.strip()]
        run_sensitivity_analysis(X_df, args.theta0, args.delta, gammas, output_dir)
        # Restore the baseline frontier CSV after sensitivity so the main file remains the baseline result.
        write_csv(layer_df, output_dir / "outputs" / "frontier_layers" / "frontier_layer_results.csv")

    # comparison analysis
    if args.run_comparison:
        run_comparison_analysis(X_df, ws, layer_df, free_bod_df, output_dir)

    print("\nFinished. Main outputs:")
    print(f"  Matrix: {output_dir / 'data' / 'processed' / 'processed_lowy_matrix.csv'}")
    print(f"  Weight set: {output_dir / 'outputs' / 'weight_set' / 'cdm_weight_set_definition.csv'}")
    print(f"  Absolute advantage: {output_dir / 'outputs' / 'absolute_advantage' / 'absolute_advantage_results.csv'}")
    print(f"  Relative advantage: {output_dir / 'outputs' / 'relative_advantage' / 'limited_bod_relative_advantage_results.csv'}")
    print(f"  Relative robustness: {output_dir / 'outputs' / 'relative_robustness' / 'relative_robust_results.csv'}")
    print(f"  Frontier layers: {output_dir / 'outputs' / 'frontier_layers' / 'frontier_layer_results.csv'}")
    print(f"  Figures: {output_dir / 'outputs' / 'figures'}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BoD--RR pipeline for Lowy Institute Asia Power Index.")
    parser.add_argument("--run-all", action="store_true", help="Run the complete ten-step pipeline.")
    parser.add_argument("--output-dir", default="bod_rr_lowy_outputs", help="Output folder.")
    parser.add_argument("--input-csv", default=None, help="Optional local raw CSV. If omitted, the script tries to scrape Lowy pages automatically.")
    parser.add_argument("--year", type=int, default=2025, help="Asia Power Index year label for scraped data; current pages are 2025.")
    parser.add_argument("--demo", action="store_true", help="Use a synthetic demo dataset for testing only.")

    parser.add_argument("--theta0", default="lowy_official", help="Nominal CDM weights. Use 'lowy_official', 'equal', scalar/list, or 'criterion:value,...'.")
    parser.add_argument("--delta", default="0.05", help="Per-criterion deviation bound. Default 0.05 means at most five percentage points per measure. Use scalar/list, or 'criterion:value,...'.")
    parser.add_argument("--gamma-theta", type=float, default=1.0, help="CDM total preference budget Gamma_theta.")
    parser.add_argument("--eps-shift", type=float, default=1e-4, help="Positive shift for ratio denominator safety.")
    parser.add_argument("--weight-samples", type=int, default=80, help="Number of support-sampled weights for visual/diagnostic output.")
    parser.add_argument("--top-n-labels", type=int, default=15, help="Number of candidates labeled in key figures.")

    parser.add_argument("--run-sensitivity", action="store_true", default=True, help="Run Gamma sensitivity analysis.")
    parser.add_argument("--no-sensitivity", dest="run_sensitivity", action="store_false", help="Skip sensitivity analysis.")
    parser.add_argument("--gamma-grid", default="0,0.5,1.0,1.5,2.0,3.0", help="Comma-separated Gamma_theta values.")

    parser.add_argument("--run-comparison", action="store_true", default=True, help="Run comparison analysis.")
    parser.add_argument("--no-comparison", dest="run_comparison", action="store_false", help="Skip comparison analysis.")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    if not args.run_all:
        parser.print_help()
        print("\nUse --run-all to execute the pipeline.")
        return
    run_all(args)


if __name__ == "__main__":
    main()
