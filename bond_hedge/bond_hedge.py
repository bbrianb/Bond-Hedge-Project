import sys
from pathlib import Path
from urllib.parse import quote

import matplotlib.pyplot as plt
import pandas as pd
import requests
from matplotlib.ticker import StrMethodFormatter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fred.fred_api import get_series

FRED_SERIES = ("DGS1", "DGS2", "DGS3", "DGS5", "DGS7")
TREASURY_TENORS = (1, 2, 3, 5, 7)
HOLDING_YEARS = 4
SIMULATION_AS_OF_DATE = pd.Timestamp("2026-03-16")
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

    chart = payload.get("chart", {})
    results = chart.get("result") or []

    result = results[0]
    timestamps = result.get("timestamp", [])
    quote_data = result.get("indicators", {}).get("quote", [{}])[0]
    closes = quote_data.get("close", [])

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
    print(market_data)
    return market_data


def interpolate_treasury_yield(row, years_remaining: int) -> float:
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


def annual_observations(market_data: pd.DataFrame) -> pd.DataFrame:
    """Select the last joint market observation on or before each anniversary."""
    market_data = market_data.sort_index()
    start_date = SIMULATION_AS_OF_DATE - pd.DateOffset(years=HOLDING_YEARS)

    rows = []
    for year in range(HOLDING_YEARS + 1):
        target_date = start_date + pd.DateOffset(years=year)
        available = market_data.loc[market_data.index <= target_date]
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
    contracts_after = 0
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
        futures_dv01 = bond_dv01(FUTURES_NOTIONAL, 0.06, 5, float(observation["DGS5"]))
        contracts_before = contracts_after
        # P&L = -contracts_before × price change × $1,000 per point ($100,000 face value ÷ 100).
        futures_pnl = (
            -contracts_before
            * (futures_price - previous_futures_price)
            * FUTURES_POINT_VALUE
            if previous_futures_price is not None
            else 0.0
        )
        futures_cumulative_pnl += futures_pnl

        cash_flow = (FACE_VALUE * COUPON_RATE if year else 0.0) + (
            FACE_VALUE if year == HOLDING_YEARS else 0.0
        )
        bond_cash += cash_flow
        bond_value_plus_cash = current_bond_value + bond_cash
        # Set the short futures position to the nearest whole-contract hedge for the bond’s DV01.
        contracts_after = round(current_bond_dv01 / futures_dv01)

        unhedged_pnl = bond_value_plus_cash - initial_bond_value
        hedged_pnl = unhedged_pnl + futures_cumulative_pnl
        rows.append(
            {
                "date": observation["date"],
                "years_remaining": years_remaining,
                "treasury_yield": treasury_yield,
                "bond_value": current_bond_value,
                "bond_dv01": current_bond_dv01,
                "futures_price": futures_price,
                "futures_dv01": futures_dv01,
                "contracts_before": contracts_before,
                "contracts_after": contracts_after,
                "date2": observation["date"],
                "cash_flow": cash_flow,
                "bond_value_plus_cash": bond_value_plus_cash,
                "period_futures_pnl": futures_pnl,
                "unhedged_pnl": unhedged_pnl,
                "hedged_pnl": hedged_pnl,
            }
        )
        previous_futures_price = futures_price

    return pd.DataFrame(rows)


def save_results_csv(results: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Save the simulation results as an unformatted CSV file."""
    if output_path is None:
        output_path = Path(__file__).with_name("bond_hedge_results.csv")
    results.to_csv(output_path, index=False)
    return output_path


def portfolio_values(results: pd.DataFrame) -> pd.DataFrame:
    """Calculate total portfolio value for hedged and unhedged positions."""
    initial_bond_value = results.iloc[0]["bond_value"]
    return pd.DataFrame(
        {
            "date": results["date"],
            "unhedged_value": initial_bond_value + results["unhedged_pnl"],
            "hedged_value": initial_bond_value + results["hedged_pnl"],
        }
    )


def save_portfolio_value_plot(
    results: pd.DataFrame, output_path: Path | None = None
) -> Path:
    """Save a chart comparing the hedged and unhedged portfolio values."""
    if output_path is None:
        output_path = Path(__file__).with_name("bond_hedge_value.png")
    values = portfolio_values(results)

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(values["date"], values["unhedged_value"], marker="o", label="Unhedged")
    axis.plot(values["date"], values["hedged_value"], marker="o", label="Hedged")
    axis.set_title("Bond Portfolio Value: Hedged vs. Unhedged")
    axis.set_xlabel("Date")
    axis.set_ylabel("Portfolio value")
    axis.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def pnl_by_period(results: pd.DataFrame) -> pd.DataFrame:
    """Return hedged and unhedged P&L changes for each period."""
    return pd.DataFrame(
        {
            "date": results["date"].iloc[1:].reset_index(drop=True),
            "period_unhedged_pnl": results["unhedged_pnl"]
            .diff()
            .iloc[1:]
            .reset_index(drop=True),
            "period_hedged_pnl": results["hedged_pnl"]
            .diff()
            .iloc[1:]
            .reset_index(drop=True),
        }
    )


def save_pnl_by_period_plot(
    results: pd.DataFrame, output_path: Path | None = None
) -> Path:
    """Save a grouped bar chart comparing P&L for each period."""
    if output_path is None:
        output_path = Path(__file__).with_name("bond_hedge_pnl_by_period.png")
    pnl = pnl_by_period(results)
    positions = range(len(pnl))
    bar_width = 0.4
    end_years = pd.to_datetime(pnl["date"]).dt.strftime("%Y")
    start_years = (
        pd.to_datetime(results["date"])
        .iloc[:-1]
        .dt.strftime("%Y")
        .reset_index(drop=True)
    )
    periods = [f"{start}–{end}" for start, end in zip(start_years, end_years)]

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.bar(
        [position - bar_width / 2 for position in positions],
        pnl["period_unhedged_pnl"],
        bar_width,
        label="Unhedged",
    )
    axis.bar(
        [position + bar_width / 2 for position in positions],
        pnl["period_hedged_pnl"],
        bar_width,
        label="Hedged",
    )
    axis.set_title("Bond P&L by Period")
    axis.set_xlabel("Period")
    axis.set_ylabel("Period P&L")
    axis.set_xticks(list(positions), periods)
    axis.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def treasury_yield_history(market_data: pd.DataFrame) -> pd.DataFrame:
    """Return daily Treasury yields over the bond-hedge simulation window."""
    start_date = SIMULATION_AS_OF_DATE - pd.DateOffset(years=HOLDING_YEARS)
    return market_data.loc[
        (market_data.index >= start_date) & (market_data.index <= SIMULATION_AS_OF_DATE),
        FRED_SERIES,
    ].sort_index()


def save_treasury_yield_plot(
    market_data: pd.DataFrame, output_path: Path | None = None
) -> Path:
    """Save a chart of daily Treasury yields during the simulation window."""
    if output_path is None:
        output_path = Path(__file__).with_name("treasury_yields.png")
    yields = treasury_yield_history(market_data)

    figure, axis = plt.subplots(figsize=(10, 6))
    for series_id, tenor in zip(FRED_SERIES, TREASURY_TENORS):
        axis.plot(yields.index, yields[series_id], label=f"{tenor}-year")
    axis.set_title("U.S. Treasury Yields During the Bond-Hedge Window")
    axis.set_xlabel("Date")
    axis.set_ylabel("Yield (%)")
    axis.grid(True, alpha=0.3)
    axis.legend(title="Constant maturity")
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def main() -> None:
    market_data = load_market_data()
    results = run_simulation(market_data)
    output_path = save_results_csv(results)
    plot_path = save_portfolio_value_plot(results)
    pnl_plot_path = save_pnl_by_period_plot(results)
    yield_plot_path = save_treasury_yield_plot(market_data)
    print("\nFour-year fixed-coupon Treasury bond with a futures hedge")
    print("Rates: FRED constant-maturity Treasury yields; futures: Yahoo Finance ZN=F closes.")
    print(
        "Assumptions: $1,000,000 face, 5% coupon, semiannual payments; "
        "hedge DV01 uses a 7-year 6% coupon proxy."
    )
    print(f"\nSaved CSV results to {output_path}")
    print(f"Saved portfolio value chart to {plot_path}")
    print(f"Saved P&L chart to {pnl_plot_path}")
    print(f"Saved Treasury yield chart to {yield_plot_path}")
    print("\nFinal bond hedge results")
    print(
        results.to_string(  # type: ignore[bad-argument-type]
            index=False,
            formatters={
                "date": lambda value: value.strftime("%Y-%m-%d"),
                "date2": lambda value: value.strftime("%Y-%m-%d"),
                "treasury_yield": "{:.2f}%".format,
                "bond_value": "${:,.0f}".format,
                "bond_dv01": "${:,.2f}".format,
                "futures_price": "{:.4f}".format,
                "estimated_futures_dv01": "${:,.2f}".format,
                "cash_flow": "${:,.0f}".format,
                "bond_value_plus_cash": "${:,.0f}".format,
                "period_futures_pnl": "${:,.0f}".format,
                "unhedged_pnl": "${:,.0f}".format,
                "hedged_pnl": "${:,.0f}".format,
            },
        )
    )


if __name__ == "__main__":
    main()