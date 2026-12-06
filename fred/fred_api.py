import os
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

BASE_URL = "https://api.stlouisfed.org/fred"
TIMEOUT_SECONDS = 30
PROJECT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


class FredError(RuntimeError):
    """Raised when FRED cannot be reached or returns unusable data."""


def fred_get(endpoint: str, **params) -> dict:
    """Call a FRED endpoint and return its JSON response."""
    load_dotenv(dotenv_path=PROJECT_ENV_FILE)
    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        raise FredError("FRED_API_KEY is not set. Add it to the project .env file.")

    try:
        response = requests.get(
            f"{BASE_URL}/{endpoint}",
            params={**params, "api_key": key, "file_type": "json"},
            headers={"Accept": "application/json"},
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise FredError(f"Could not reach FRED ({type(exc).__name__}).") from None

    try:
        data = response.json()
    except ValueError:
        raise FredError(f"FRED returned an invalid response (HTTP {response.status_code}).") from None

    if "error_message" in data:
        raise FredError(f"FRED error {data.get('error_code')}: {data['error_message']}")
    return data


def _to_series(observations: list[dict], series_id: str) -> pd.Series:
    """Convert FRED observations to a chronological date-indexed series."""
    if not observations:
        raise FredError(f"FRED returned no observations for {series_id}.")
    frame = pd.DataFrame(observations)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    return frame.set_index("date")["value"].rename(series_id).sort_index()


def get_latest(series_id: str, n: int = 10) -> pd.Series:
    """Fetch the most recent n observations of a FRED series, oldest first."""
    data = fred_get(
        "series/observations", series_id=series_id, sort_order="desc", limit=n
    )
    return _to_series(data.get("observations", []), series_id)


def get_series(
    series_id: str, start: str | None = None, end: str | None = None
) -> pd.Series:
    """Fetch a FRED series, optionally bounded by YYYY-MM-DD dates."""
    params = {"series_id": series_id}
    if start:
        params["observation_start"] = start
    if end:
        params["observation_end"] = end
    data = fred_get("series/observations", **params)
    return _to_series(data.get("observations", []), series_id)


def get_series_info(series_id: str) -> dict:
    """Return metadata for a FRED series."""
    series = fred_get("series", series_id=series_id).get("seriess", [])
    if not series:
        raise FredError(f"FRED has no series with ID {series_id}.")
    return series[0]