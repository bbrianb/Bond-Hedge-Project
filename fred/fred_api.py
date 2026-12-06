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


def get_latest(series_id: str, n: int = 10) -> pd.Series:
    """Fetch the most recent n observations of a FRED series, oldest first."""
    load_dotenv(dotenv_path=PROJECT_ENV_FILE)
    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        raise FredError("FRED_API_KEY is not set. Add it to the project .env file.")

    try:
        response = requests.get(
            f"{BASE_URL}/series/observations",
            params={
                "series_id": series_id,
                "sort_order": "desc",
                "limit": n,
                "api_key": key,
                "file_type": "json",
            },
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

    observations = data.get("observations", [])
    if not observations:
        raise FredError(f"FRED returned no observations for {series_id}.")

    frame = pd.DataFrame(observations)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    return frame.set_index("date")["value"].rename(series_id).sort_index()