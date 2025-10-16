"""
Google Trends Fetcher via SerpApi
Author: Marek Gierat
Assisted by: ChatGPT (OpenAI GPT-5)
License: MIT

Description:
Tool for fetching Google Trends data via SerpApi and writing results to Google Sheets.
Developed with AI-assisted refactoring and documentation support.
"""


import os
import re
import time
import random
import requests
import pandas as pd
import gspread
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeout
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from google.oauth2 import service_account
from dateutil import parser

# =========================
# CONFIGURATION
# =========================
# ---- Runtime tuning ----
MAX_CONCURRENCY = 5          # Number of parallel SerpApi calls
READ_TIMEOUT = 60            # Max time waiting for response (seconds)
CONNECT_TIMEOUT = 8          # Max time establishing connection (seconds)
TASK_TIMEOUT = 90            # Hard timeout per future/thread
TZ_DEFAULT = 0               # Default timezone (0 = UTC)
NO_CACHE = False             # Force SerpApi cache bypass (slower, fresher data)
MAX_TERMS_PER_COMPARE = 5    # Limit compare queries to 5 keywords for stability
JITTER_MIN, JITTER_MAX = 0.25, 0.6  # Randomized delay between API calls

# ---- External resources ----
SPREADSHEET_URL = "https://docs.google.com/spreadsheets/d/REDACTED/edit"  # <- anonymized
SERVICE_ACCOUNT_FILE = "/path/to/service_account.json"                    # <- anonymized

# ---- API key (prefer environment variable for safety) ----
API_KEY = os.getenv("SERPAPI_KEY", "YOUR_SERPAPI_KEY_PLACEHOLDER")

# =========================
# HELPER FUNCTIONS
# =========================

def extract_start_date(date_range: str) -> str:
    """
    Extracts the start date (YYYY-MM-DD) from Google Trends' date labels.
    Handles multiple possible formats such as:
    - "Sep 3, 2025"
    - "Sep 3 – 9, 2025"
    - "Sep 3 – Sep 9, 2025"
    - "2025-09-03" (already ISO)
    """
    if not isinstance(date_range, str):
        return ""
    s = date_range.replace('\u2009', ' ').strip()

    # Direct ISO format
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s

    # Pattern with year at the end ("Sep 3 – 9, 2025")
    m_with_year = re.search(r'^[A-Za-z]{3,}\s+\d{1,2}(?:\s*[–-]\s*\d{1,2})?,\s*\d{4}', s)
    if m_with_year:
        head = re.match(r'^[A-Za-z]{3,}\s+\d{1,2}', s)
        tail_year = re.search(r'\d{4}', s)
        if head and tail_year:
            try:
                full = f"{head.group()}, {tail_year.group()}"
                return parser.parse(full).strftime("%Y-%m-%d")
            except Exception:
                pass

    # Single full date ("Sep 3, 2025")
    m_full = re.search(r'^[A-Za-z]{3,}\s+\d{1,2},\s*\d{4}', s)
    if m_full:
        try:
            return parser.parse(m_full.group()).strftime("%Y-%m-%d")
        except Exception:
            return ""

    # Range spanning two months ("Sep 3 – Oct 9, 2025")
    m_span = re.search(r'^([A-Za-z]{3,}\s+\d{1,2})\s*[–-]\s*[A-Za-z]{3,}\s+\d{1,2},\s*(\d{4})', s)
    if m_span:
        try:
            full = f"{m_span.group(1)}, {m_span.group(2)}"
            return parser.parse(full).strftime("%Y-%m-%d")
        except Exception:
            return ""

    return ""

def clean_geo(geo: str) -> str:
    """Ensures geo code is uppercase and valid (e.g., 'US', 'PL', 'US-CA')."""
    if not geo:
        return ""
    geo = geo.strip().upper()
    if re.fullmatch(r"[A-Z]{2}(?:-[A-Z0-9]{1,3})?", geo):
        return geo
    return ""

def split_compare_query(q: str):
    """Splits a compare-mode query string (comma-separated) into a list of keywords."""
    parts = [p.strip() for p in (q or "").split(",")]
    return [p for p in parts if p]

# =========================
# HTTP SESSION SETUP
# =========================
def make_http_session():
    """
    Creates a requests.Session configured with retry logic and backoff.
    Helps mitigate transient network or API errors.
    """
    retry = Retry(
        total=6,
        connect=3,
        read=3,
        backoff_factor=1.2,  # exponential backoff
        status_forcelist=[408, 429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32)
    s = requests.Session()
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": "GoogleTrendsFetcher/3.1 (+public-shared)"})
    return s

HTTP = make_http_session()

# =========================
# SERPAPI REQUEST FUNCTION
# =========================
def serpapi_trends_call(q: str, geo: str, date_str: str, api_key: str,
                        hl: str = "en", data_type: str = "TIMESERIES",
                        gprop: str = "", tz: int | None = TZ_DEFAULT,
                        no_cache: bool = NO_CACHE):
    """
    Performs a single call to SerpApi's Google Trends endpoint.
    Includes retry, timing logs, and jitter to reduce throttling.
    """
    base_url = "https://serpapi.com/search.json"
    params = {
        "engine": "google_trends",
        "q": q,
        "geo": geo,
        "hl": hl,
        "date": date_str,
        "data_type": data_type,
        "api_key": api_key
    }
    if gprop:
        params["gprop"] = gprop
    if tz is not None:
        params["tz"] = tz
    if no_cache:
        params["no_cache"] = "true"

    t0 = time.time()
    try:
        resp = HTTP.get(base_url, params=params, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
        elapsed = time.time() - t0
        status = resp.status_code
        try:
            data = resp.json()
        except Exception:
            data = {}
        if status != 200:
            print(f"⚠️ HTTP {status} ({elapsed:.2f}s): {resp.text[:200]}")
        if data.get("error"):
            print(f"❗ SerpApi error ({elapsed:.2f}s): {data.get('error')}")
        # Add small random delay between calls
        time.sleep(random.uniform(JITTER_MIN, JITTER_MAX))
        return data, status, elapsed, data.get("error")
    except requests.RequestException as e:
        elapsed = time.time() - t0
        print(f"🌐 Network error after {elapsed:.2f}s: {e}")
        time.sleep(random.uniform(JITTER_MIN, JITTER_MAX))
        return {}, None, elapsed, str(e)

# =========================
# FETCH WRAPPER (WITH FALLBACK)
# =========================
def fetch_trends(q_raw: str, geo_raw: str, timeframe: str, api_key: str):
    """
    Fetches Google Trends data for one query and country.
    If no results for a custom range, retries with 'today 3-m' fallback.
    """
    q = (q_raw or "").strip()
    geo = clean_geo(geo_raw)
    date_in = (timeframe or "").strip()

    data, status, elapsed, err = serpapi_trends_call(
        q=q, geo=geo, date_str=date_in, api_key=api_key
    )
    timeline = data.get("interest_over_time", {}).get("timeline_data", [])
    if timeline:
        return timeline, "exact", {"q": q, "geo": geo, "date": date_in}, status, elapsed, err

    # Fallback logic for custom ranges
    is_custom = (" " in date_in and "-" in date_in) and not date_in.lower().startswith("today")
    if is_custom:
        data2, status2, elapsed2, err2 = serpapi_trends_call(
            q=q, geo=geo, date_str="today 3-m", api_key=api_key
        )
        timeline2 = data2.get("interest_over_time", {}).get("timeline_data", [])
        if timeline2:
            return timeline2, "today_3m", {"q": q, "geo": geo, "date": "today 3-m"}, status2, elapsed2, err2

    return [], "no_data", {"q": q, "geo": geo, "date": date_in}, status, elapsed, err

# =========================
# PROCESS A SINGLE SHEET ROW
# =========================
def process_row(query: str, country: str, start_date: str, api_key: str):
    """
    Processes a single (query, country) pair:
    - Detects compare-mode (comma-separated)
    - Fetches data
    - Parses timeline into clean tabular rows
    """
    if not query:
        return []

    # Detect compare-mode
    is_compare_mode = ("," in query)
    q_list = split_compare_query(query) if is_compare_mode else [query.strip()]
    if is_compare_mode and len(q_list) > MAX_TERMS_PER_COMPARE:
        print(f"ℹ️ Limiting compare to {MAX_TERMS_PER_COMPARE} terms for stability.")
        q_list = q_list[:MAX_TERMS_PER_COMPARE]

    q_for_api = ", ".join(q_list) if is_compare_mode else q_list[0]
    print(f"➡️  Fetching for: {query} ({country}) [Compare: {is_compare_mode}]")

    # Fetch data
    timeline, attempt_label, final_params, status, elapsed, err = fetch_trends(
        q_raw=q_for_api, geo_raw=country, timeframe=start_date, api_key=api_key
    )

    if not timeline:
        print(f"⚠️ No data for: {query} ({country}) | HTTP:{status} t={elapsed:.2f}s err={err}")
        return []

    rows = []
    for entry in timeline:
        date_label = entry.get("date")
        timestamp = entry.get("timestamp")
        values = entry.get("values", [])

        if is_compare_mode:
            # Handle multiple terms in one response
            term_count = len(q_list)
            for idx, v in enumerate(values):
                if idx >= len(q_list):
                    continue
                rows.append({
                    "query": q_list[idx],
                    "country": final_params.get("geo") or country,
                    "google_label": date_label,
                    "date": extract_start_date(date_label),
                    "timestamp": timestamp,
                    "value": v.get("value"),
                    "extracted_value": v.get("extracted_value"),
                    "attempt": attempt_label,
                    "effective_date": final_params.get("date"),
                    "compare_set": q_for_api,
                    "term_index": idx + 1,
                    "term_count": term_count
                })
        else:
            # Single-term mode
            for v in values:
                rows.append({
                    "query": q_list[0],
                    "country": final_params.get("geo") or country,
                    "google_label": date_label,
                    "date": extract_start_date(date_label),
                    "timestamp": timestamp,
                    "value": v.get("value"),
                    "extracted_value": v.get("extracted_value"),
                    "attempt": attempt_label,
                    "effective_date": final_params.get("date"),
                    "compare_set": "",
                    "term_index": 1,
                    "term_count": 1
                })
    return rows

# =========================
# MAIN REPORT LOGIC
# =========================
def run_report(criteria_name, results_name, spreadsheet_url, service_account_path, api_key):
    """
    Reads queries and countries from a "criteria" sheet,
    fetches Google Trends data for each pair in parallel,
    then writes results into a "results" sheet.
    """
    # --- Google Sheets setup ---
    SCOPES = ['https://www.googleapis.com/auth/spreadsheets']
    creds = service_account.Credentials.from_service_account_file(service_account_path, scopes=SCOPES)
    gc = gspread.authorize(creds)
    spreadsheet = gc.open_by_url(spreadsheet_url)
    criteria_sheet = spreadsheet.worksheet(criteria_name)
    results_sheet = spreadsheet.worksheet(results_name)

    # --- Input data ---
    queries = criteria_sheet.col_values(1)[1:]   # column A (skip header)
    countries = criteria_sheet.col_values(2)[1:] # column B (skip header)
    start_date = (criteria_sheet.acell("C2").value or "").strip()

    print(f"\n📊 {results_name} – START")
    print(f"🔍 Queries: {queries}")
    print(f"🌍 Countries: {countries}")
    print(f"📅 Date range: {start_date}")

    if not queries or not countries or not start_date:
        print(f"⚠️ Missing input data in {criteria_name}")
        return

    all_rows = []

    # --- Parallel execution ---
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as ex:
        futures_map = {ex.submit(process_row, q, c, start_date, api_key): (q, c)
                       for q, c in zip(queries, countries)}

        for fut in as_completed(futures_map):
            q, c = futures_map[fut]
            try:
                rows = fut.result(timeout=TASK_TIMEOUT)
                if rows:
                    all_rows.extend(rows)
            except FuturesTimeout:
                # fallback in case of timeout
                print(f"⏱️ Timeout: {q} ({c}) — fallback 'today 3-m'.")
                try:
                    tmp_rows = process_row(q, c, "today 3-m", api_key)
                    all_rows.extend(tmp_rows)
                except Exception as e:
                    print(f"❗ Fallback failed for {q} ({c}): {e}")
            except Exception as e:
                print(f"❗ Error for {q} ({c}): {e}")

    # --- Write results ---
    df = pd.DataFrame(all_rows)
    print(f"✅ Collected {len(df)} records")
    if not df.empty:
        cols = [
            "query", "country", "google_label", "date", "timestamp",
            "value", "extracted_value", "attempt", "effective_date",
            "compare_set", "term_index", "term_count"
        ]
        df = df[cols]
        results_sheet.clear()
        results_sheet.update([df.columns.values.tolist()] + df.values.tolist())
        print(f"💾 Written to sheet: {results_name}")
    else:
        print("⚠️ No data to write.")

# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    # List of criteria-result sheet pairs
    sheets = [
        ("Criteria_01", "Results_01"),
        ("Criteria_02", "Results_02"),
        ("Criteria_03", "Results_03"),
        ("Criteria_04", "Results_04"),
    ]

    # Loop through each pair sequentially
    for crit, res in sheets:
        run_report(crit, res, SPREADSHEET_URL, SERVICE_ACCOUNT_FILE, API_KEY)
        # Add small randomized delay between runs (reduces throttling risk)
        time.sleep(1 + random.uniform(0, 0.6))
