import sys
from collections.abc import Hashable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fred.fred_api import get_series

FRED_SERIES = ("DGS1", "DGS2", "DGS3", "DGS5", "DGS7")
TREASURY_TENORS = (1, 2, 3, 5, 7)
HOLDING_YEARS = 4
FACE_VALUE = 1_000_000
COUPON_RATE = 0.05
ANNUAL_PAYMENTS = 2
FUTURES_TICKER = "ZN=F"
FUTURES_NOTIONAL = 100_000
FUTURES_POINT_VALUE = 1_000
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart"
TIMEOUT_SECONDS = 30


def get_futures_prices() -> pd.Series:
    """Fetch daily closes for Yahoo Finance's continuous 10-year note future."""
    try:
        response = requests.get(
            f"{YAHOO_CHART_URL}/{quote(FUTURES_TICKER, safe='')}",
            params={"range": "5y", "interval": "1d"},
            headers={
                "Accept": "application/json",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            },
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not retrieve Yahoo Finance futures data ({type(exc).__name__}, "
        ) from None
    except ValueError:
        raise RuntimeError("Yahoo Finance returned an invalid response.") from None

    chart = payload.get("chart", {})
    if chart.get("error"):
        description = chart["error"].get("description", "unknown error")
        raise RuntimeError(f"Yahoo Finance error: {description}")
    results = chart.get("result") or []
    if not results:
        raise RuntimeError(f"Yahoo Finance returned no data for {FUTURES_TICKER}.")

    result = results[0]
    timestamps = result.get("timestamp", [])
    quote_data = result.get("indicators", {}).get("quote", [{}])[0]
    closes = quote_data.get("close", [])
    if not timestamps or len(timestamps) != len(closes):
        raise RuntimeError("Yahoo Finance returned incomplete futures price data.")

    dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_localize(None).normalize()
    prices = pd.Series(closes, index=dates, name="futures_price", dtype="float64")
    return prices.dropna().sort_index()


def load_market_data() -> pd.DataFrame:
    """Join recent Treasury yields with observed continuous futures closes."""
    start_date = (pd.Timestamp.today().normalize() - pd.DateOffset(years=5)).strftime(
        "%Y-%m-%d"
    )
    yields = pd.concat(
        [get_series(series_id, start=start_date) for series_id in FRED_SERIES], axis=1
    )
    market_data = pd.concat([yields, get_futures_prices()], axis=1)
    market_data = market_data.dropna().sort_index()
    if market_data.empty:
        raise RuntimeError("No overlapping Treasury yield and futures data was found.")
    return market_data


def interpolate_treasury_yield(row: Mapping[Hashable, Any], years_remaining: int) -> float:
    for lower, upper in zip(TREASURY_TENORS, TREASURY_TENORS[1:]):
        if lower <= years_remaining <= upper:
            lower_yield = float(row[f"DGS{lower}"])
            upper_yield = float(row[f"DGS{upper}"])
            weight = (years_remaining - lower) / (upper - lower)
            return lower_yield + weight * (upper_yield - lower_yield)
    raise ValueError()


def bond_price(
    face_value: float,
    coupon_rate: float,
    years_remaining: int,
    yield_percent: float,
    frequency: int = ANNUAL_PAYMENTS,
) -> float:
    """Price a fixed-coupon bond using a nominal yield compounded by frequency."""
    if years_remaining <= 0:
        return 0.0
    periods = years_remaining * frequency
    periodic_yield = yield_percent / 100 / frequency
    if periodic_yield <= -1:
        raise ValueError("Yield produces a non-positive discount factor.")
    discount_factor = 1 + periodic_yield
    coupon_payment = face_value * coupon_rate / frequency
    return sum(
        coupon_payment / discount_factor**period for period in range(1, periods + 1)
    ) + face_value / discount_factor**periods


def bond_dv01(
    face_value: float,
    coupon_rate: float,
    years_remaining: int,
    yield_percent: float,
    frequency: int = ANNUAL_PAYMENTS,
) -> float:
    """Estimate dollar price change for a one-basis-point yield move."""
    price_down = bond_price(
        face_value, coupon_rate, years_remaining, yield_percent - 0.01, frequency
    )
    price_up = bond_price(
        face_value, coupon_rate, years_remaining, yield_percent + 0.01, frequency
    )
    return (price_down - price_up) / 2


def estimate_futures_dv01(yield_percent: float) -> float:
    """Estimate one-contract DV01 with a 7-year, 6% coupon Treasury proxy."""
    return bond_dv01(FUTURES_NOTIONAL, 0.06, 7, yield_percent)


def annual_observations(market_data: pd.DataFrame) -> pd.DataFrame:
    """Select the last joint market observation on or before each anniversary."""
    if market_data.empty:
        raise ValueError("Market data is empty.")
    market_data = market_data.sort_index()
    latest_date = market_data.index.max()
    start_date = latest_date - pd.DateOffset(years=HOLDING_YEARS)
    if market_data.index.min() > start_date:
        raise ValueError("Not enough overlapping market data for a four-year example.")

    rows = []
    for year in range(HOLDING_YEARS + 1):
        target_date = start_date + pd.DateOffset(years=year)
        available = market_data.loc[market_data.index <= target_date]
        if available.empty:  # type: ignore[unresolved-references]
            raise ValueError("Not enough overlapping market data for a four-year example.")
        row = available.iloc[-1].to_dict()  # type: ignore[unresolved-references]
        row["date"] = available.index[-1]  # type: ignore[unresolved-references]
        row["year"] = year
        rows.append(row)
    return pd.DataFrame(rows).set_index("year")


def run_simulation(market_data: pd.DataFrame) -> pd.DataFrame:
    """Calculate annual bond returns and an approximate futures hedge."""
    observations = annual_observations(market_data)
    rows = []
    bond_cash = 0.0
    futures_cumulative_pnl = 0.0
    contracts_short = 0
    previous_futures_price = None
    initial_bond_value = None

    for year, observation in enumerate(observations.to_dict(orient="records")):
        years_remaining = HOLDING_YEARS - year
        treasury_yield = (
            interpolate_treasury_yield(observation, years_remaining)
            if years_remaining
            else 0.0
        )
        if years_remaining:
            current_bond_value = bond_price(
                FACE_VALUE, COUPON_RATE, years_remaining, treasury_yield
            )
            current_bond_dv01 = bond_dv01(
                FACE_VALUE, COUPON_RATE, years_remaining, treasury_yield
            )
        else:
            current_bond_value = 0.0
            current_bond_dv01 = 0.0

        if initial_bond_value is None:
            initial_bond_value = current_bond_value

        futures_price = float(observation["futures_price"])
        futures_dv01 = estimate_futures_dv01(float(observation["DGS7"]))
        contracts_held = contracts_short
        futures_pnl = (
            -contracts_held
            * (futures_price - previous_futures_price)
            * FUTURES_POINT_VALUE
            if previous_futures_price is not None
            else 0.0
        )
        futures_cumulative_pnl += futures_pnl

        coupon_cash = FACE_VALUE * COUPON_RATE if year else 0.0
        principal_return = FACE_VALUE if year == HOLDING_YEARS else 0.0
        bond_cash += coupon_cash + principal_return
        # Set the short futures position to the nearest whole-contract hedge for the bond’s DV01.
        target_contracts = round(current_bond_dv01 / futures_dv01)
        contracts_short = target_contracts

        unhedged_pnl = current_bond_value + bond_cash - initial_bond_value
        hedged_pnl = unhedged_pnl + futures_cumulative_pnl
        rows.append(
            {
                "date": observation["date"],
                "years_remaining": years_remaining,
                "treasury_yield": treasury_yield,
                "bond_value": current_bond_value,
                "bond_dv01": current_bond_dv01,
                "futures_price": futures_price,
                "estimated_futures_dv01": futures_dv01,
                "contracts_held": contracts_held,
                "contracts_short_after_rebalance": contracts_short,
                "coupon_cash": coupon_cash,
                "principal_return": principal_return,
                "futures_pnl": futures_pnl,
                "unhedged_pnl": unhedged_pnl,
                "hedged_pnl": hedged_pnl,
            }
        )
        previous_futures_price = futures_price

    return pd.DataFrame(rows)


def main() -> None:
    results = run_simulation(load_market_data())
    print("Four-year fixed-coupon Treasury bond with a futures hedge")
    print("Rates: FRED constant-maturity Treasury yields; futures: Yahoo Finance ZN=F closes.")
    print(
        "Assumptions: $1,000,000 face, 5% coupon, semiannual payments; "
        "hedge DV01 uses a 7-year 6% coupon proxy."
    )
    print(
        "ZN=F is a continuous front-month series; CTD/conversion factors, "
        "transaction costs, financing, and roll execution are not modeled."
    )
    print("\nZN=F futures details")
    print(
        results[
            [
                "date",
                "futures_price",
                "estimated_futures_dv01",
                "contracts_held",
                "contracts_short_after_rebalance",
                "futures_pnl",
            ]
        ].to_string(  # type: ignore[bad-argument-type]
            index=False,
            formatters={
                "date": lambda value: value.strftime("%Y-%m-%d"),
                "futures_price": "{:.4f}".format,
                "estimated_futures_dv01": "${:,.2f}".format,
                "futures_pnl": "${:,.0f}".format,
            },
        )
    )
    print("\nFinal bond hedge results")
    print(
        results.to_string(
            index=False,
            formatters={
                "date": lambda value: value.strftime("%Y-%m-%d"),
                "treasury_yield": "{:.2f}%".format,
                "bond_value": "${:,.0f}".format,
                "bond_dv01": "${:,.2f}".format,
                "futures_price": "{:.4f}".format,
                "estimated_futures_dv01": "${:,.2f}".format,
                "coupon_cash": "${:,.0f}".format,
                "principal_return": "${:,.0f}".format,
                "futures_pnl": "${:,.0f}".format,
                "unhedged_pnl": "${:,.0f}".format,
                "hedged_pnl": "${:,.0f}".format,
            },
        )
    )


if __name__ == "__main__":
    main()