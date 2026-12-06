import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from bond_hedge.bond_hedge import (
    annual_observations,
    bond_dv01,
    bond_price,
    get_futures_prices,
    pnl_by_period,
    portfolio_values,
    run_simulation,
    save_results_csv,
    save_pnl_by_period_plot,
    save_portfolio_value_plot,
    save_treasury_yield_plot,
    treasury_yield_history,
)


class BondPricingTests(unittest.TestCase):
    def test_coupon_bond_is_at_par_when_coupon_matches_yield(self):
        self.assertAlmostEqual(bond_price(1_000_000, 0.05, 4, 5.0), 1_000_000)

    def test_dv01_is_positive_and_price_falls_when_yield_rises(self):
        base_price = bond_price(1_000_000, 0.05, 4, 5.0)
        higher_yield_price = bond_price(1_000_000, 0.05, 4, 5.1)

        self.assertGreater(bond_dv01(1_000_000, 0.05, 4, 5.0), 0)
        self.assertLess(higher_yield_price, base_price)


class MarketDataTests(unittest.TestCase):
    @patch("bond_hedge.bond_hedge.requests.get")
    def test_futures_prices_parse_to_market_local_dates(self, get):
        timestamp = int(pd.Timestamp("2026-12-03", tz="UTC").timestamp())
        response = Mock()
        response.json.return_value = {
            "chart": {
                "result": [
                    {
                        "timestamp": [timestamp],
                        "indicators": {"quote": [{"close": [110.25]}]},
                    }
                ]
            }
        }
        get.return_value = response

        prices = get_futures_prices()

        self.assertEqual(prices.index, pd.DatetimeIndex(["2026-12-03"]))
        self.assertEqual(prices.iloc[0], 110.25)
        self.assertEqual(get.call_args.kwargs["params"], {"range": "5y", "interval": "1d"})


class SimulationTests(unittest.TestCase):
    def setUp(self):
        dates = pd.to_datetime(
            ["2022-01-03", "2023-01-03", "2024-01-03", "2025-01-03", "2026-01-03"]
        )
        self.market_data = pd.DataFrame(
            {
                "DGS1": [5.0] * 5,
                "DGS2": [5.0] * 5,
                "DGS3": [5.0] * 5,
                "DGS5": [5.0] * 5,
                "DGS7": [5.0] * 5,
                "futures_price": [110.0, 109.0, 108.0, 109.0, 108.0],
            },
            index=dates,
        )

    def test_annual_observations_choose_anniversary_data(self):
        observations = annual_observations(self.market_data)

        self.assertEqual(list(observations.index), [0, 1, 2, 3, 4])
        self.assertEqual(observations.iloc[0]["date"], pd.Timestamp("2022-01-03"))
        self.assertEqual(observations.iloc[-1]["date"], pd.Timestamp("2026-01-03"))

    def test_annual_observations_use_march_2026_as_reference_date(self):
        market_data = self.market_data.copy()
        market_data.loc[pd.Timestamp("2026-12-03")] = market_data.iloc[-1]

        observations = annual_observations(market_data)

        self.assertEqual(observations.iloc[-1]["date"], pd.Timestamp("2026-01-03"))

    def test_simulation_uses_real_price_changes_for_futures_pnl(self):
        results = run_simulation(self.market_data)

        self.assertEqual(len(results), 5)
        self.assertAlmostEqual(results.iloc[0]["bond_value"], 1_000_000)
        self.assertEqual(results.iloc[-1]["bond_value"], 0)
        self.assertEqual(
            results.iloc[1]["period_futures_pnl"],
            results.iloc[1]["contracts_before"] * 1_000,
        )
        self.assertAlmostEqual(results.iloc[-1]["unhedged_pnl"], 200_000)

    def test_cash_flow_combines_coupon_and_principal(self):
        results = run_simulation(self.market_data)

        self.assertEqual(list(results["cash_flow"]), [0, 50_000, 50_000, 50_000, 1_050_000])
        self.assertNotIn("coupon_cash", results.columns)
        self.assertNotIn("principal_return", results.columns)

    def test_contracts_after_date_follows_contracts_after(self):
        results = run_simulation(self.market_data)
        contracts_after_index = results.columns.get_loc("contracts_after")

        self.assertEqual(
            results.columns[contracts_after_index + 1], "contracts_after_date"
        )
        self.assertEqual(list(results["contracts_after_date"]), list(results["date"]))

    def test_bond_value_plus_cash_column_follows_cash_flow(self):
        results = run_simulation(self.market_data)
        cash_flow_index = results.columns.get_loc("cash_flow")

        self.assertEqual(
            results.columns[cash_flow_index + 1], "bond_value_plus_cash"
        )
        self.assertEqual(
            results.columns[cash_flow_index + 2], "period_futures_pnl"
        )
        for actual, expected in zip(
            results["bond_value_plus_cash"],
            [1_000_000, 1_050_000, 1_100_000, 1_150_000, 1_200_000],
        ):
            self.assertAlmostEqual(actual, expected)

    def test_simulation_results_are_saved_as_unformatted_csv(self):
        results = run_simulation(self.market_data)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "results.csv"
            saved_path = save_results_csv(results, output_path)
            saved_results = pd.read_csv(saved_path)

        self.assertEqual(list(saved_results.columns), list(results.columns))
        self.assertEqual(saved_results.loc[0, "date"], "2022-01-03")
        self.assertEqual(saved_results.loc[1, "cash_flow"], 50_000)
        self.assertEqual(
            saved_results.loc[1, "period_futures_pnl"],
            results.iloc[1]["period_futures_pnl"],
        )

    def test_portfolio_values_include_cash_flows_and_futures_pnl(self):
        results = run_simulation(self.market_data)

        values = portfolio_values(results)

        self.assertAlmostEqual(values.iloc[0]["unhedged_value"], 1_000_000)
        self.assertAlmostEqual(
            values.iloc[-1]["unhedged_value"], 1_200_000
        )
        self.assertEqual(
            list(values["hedged_value"] - values["unhedged_value"]),
            list(results["hedged_pnl"] - results["unhedged_pnl"]),
        )

    def test_portfolio_value_chart_is_saved_as_png(self):
        results = run_simulation(self.market_data)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "bond_hedge_value.png"
            saved_path = save_portfolio_value_plot(results, output_path)

            self.assertEqual(saved_path, output_path)
            self.assertTrue(saved_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_pnl_chart_uses_period_pnl_and_excludes_starting_baseline(self):
        results = run_simulation(self.market_data)

        pnl = pnl_by_period(results)

        self.assertEqual(
            list(pnl.columns),
            ["date", "period_unhedged_pnl", "period_hedged_pnl"],
        )
        self.assertEqual(len(pnl), len(results) - 1)
        self.assertEqual(list(pnl["date"]), list(results["date"].iloc[1:]))
        self.assertEqual(
            list(pnl["period_unhedged_pnl"]),
            list(results["unhedged_pnl"].diff().iloc[1:]),
        )
        self.assertEqual(
            list(pnl["period_hedged_pnl"]),
            list(results["hedged_pnl"].diff().iloc[1:]),
        )
        self.assertEqual(
            list(pnl["period_hedged_pnl"] - pnl["period_unhedged_pnl"]),
            list(results["period_futures_pnl"].iloc[1:]),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "bond_hedge_pnl_by_period.png"
            saved_path = save_pnl_by_period_plot(results, output_path)

            self.assertEqual(saved_path, output_path)
            self.assertTrue(saved_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_treasury_yield_history_is_limited_to_simulation_window(self):
        market_data = self.market_data.copy()
        market_data.loc[pd.Timestamp("2022-03-16")] = market_data.iloc[0]
        market_data.loc[pd.Timestamp("2026-03-16")] = market_data.iloc[-1]
        market_data.loc[pd.Timestamp("2026-03-17")] = market_data.iloc[-1]

        history = treasury_yield_history(market_data)

        self.assertEqual(
            list(history.columns), ["DGS1", "DGS2", "DGS3", "DGS5", "DGS7"]
        )
        self.assertEqual(history.index[0], pd.Timestamp("2022-03-16"))
        self.assertEqual(history.index[-1], pd.Timestamp("2026-03-16"))
        self.assertNotIn(pd.Timestamp("2026-03-17"), history.index)

    def test_treasury_yield_chart_is_saved_as_png(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "treasury_yields.png"
            saved_path = save_treasury_yield_plot(self.market_data, output_path)

            self.assertEqual(saved_path, output_path)
            self.assertTrue(saved_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()