import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import pandas as pd

from fred.fred_api import FredError, get_latest, get_series, get_series_info


class GetLatestTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    @patch("fred.fred_api.load_dotenv", create=True)
    @patch("fred.fred_api.requests.get")
    def test_loads_api_key_from_project_env(self, get, load_dotenv):
        def load_project_env(dotenv_path):
            expected_path = Path(__file__).resolve().parents[1] / ".env"
            self.assertEqual(dotenv_path, expected_path)
            os.environ["FRED_API_KEY"] = "test-key"

        load_dotenv.side_effect = load_project_env
        response = Mock()
        response.json.return_value = {
            "observations": [{"date": "2026-01-01", "value": "4.1"}]
        }
        get.return_value = response

        get_latest("DGS10", n=1)

        load_dotenv.assert_called_once_with(
            dotenv_path=Path(__file__).resolve().parents[1] / ".env"
        )
        self.assertEqual(get.call_args.kwargs["params"]["api_key"], "test-key")

    @patch.dict(os.environ, {"FRED_API_KEY": "test-key"})
    @patch("fred.fred_api.requests.get")
    def test_returns_date_indexed_series_in_chronological_order(self, get):
        response = Mock()
        response.json.return_value = {
            "observations": [
                {"date": "2026-01-02", "value": "4.2"},
                {"date": "2026-01-01", "value": "4.1"},
            ]
        }
        get.return_value = response

        result = get_latest("DGS10", n=2)

        expected = pd.Series(
            [4.1, 4.2],
            index=pd.DatetimeIndex(["2026-01-01", "2026-01-02"], name="date"),
            name="DGS10",
        )
        pd.testing.assert_series_equal(result, expected)
        self.assertEqual(get.call_args.kwargs["params"]["api_key"], "test-key")
        self.assertEqual(get.call_args.kwargs["params"]["limit"], 2)


class SeriesTests(unittest.TestCase):
    @patch.dict(os.environ, {"FRED_API_KEY": "test-key"})
    @patch("fred.fred_api.requests.get")
    def test_get_series_returns_date_indexed_values_and_applies_date_range(self, get):
        response = Mock()
        response.json.return_value = {
            "observations": [
                {"date": "2026-01-02", "value": "4.2"},
                {"date": "2026-01-01", "value": "4.1"},
            ]
        }
        get.return_value = response

        result = get_series("DGS10", start="2026-01-01", end="2026-01-02")

        expected = pd.Series(
            [4.1, 4.2],
            index=pd.DatetimeIndex(["2026-01-01", "2026-01-02"], name="date"),
            name="DGS10",
        )
        pd.testing.assert_series_equal(result, expected)
        self.assertTrue(get.call_args.args[0].endswith("/series/observations"))
        self.assertEqual(get.call_args.kwargs["params"]["observation_start"], "2026-01-01")
        self.assertEqual(get.call_args.kwargs["params"]["observation_end"], "2026-01-02")

    @patch.dict(os.environ, {"FRED_API_KEY": "test-key"})
    @patch("fred.fred_api.requests.get")
    def test_get_series_info_returns_metadata(self, get):
        response = Mock()
        metadata = {"id": "DGS10", "title": "10-Year Treasury"}
        response.json.return_value = {"seriess": [metadata]}
        get.return_value = response

        self.assertEqual(get_series_info("DGS10"), metadata)
        self.assertTrue(get.call_args.args[0].endswith("/series"))
        self.assertEqual(get.call_args.kwargs["params"]["series_id"], "DGS10")

    @patch.dict(os.environ, {"FRED_API_KEY": "test-key"})
    @patch("fred.fred_api.requests.get")
    def test_get_series_info_rejects_unknown_series(self, get):
        response = Mock()
        response.json.return_value = {"seriess": []}
        get.return_value = response

        with self.assertRaisesRegex(FredError, "no series with ID UNKNOWN"):
            get_series_info("UNKNOWN")

    def test_project_and_run_configuration_use_the_same_python_sdk(self):
        project_root = Path(__file__).resolve().parents[1]
        module = ET.parse(project_root / ".idea" / "Bond-Hedge-Project.iml").getroot()
        run_config = ET.parse(project_root / ".run" / "yield-curve.run.xml").getroot()

        python_facet = module.find("./component[@name='FacetManager']/facet[@type='Python']/configuration")
        run_sdk = run_config.find(".//option[@name='SDK_NAME']")

        self.assertIsNotNone(python_facet)
        self.assertIsNotNone(run_sdk)
        self.assertEqual(python_facet.get("sdkName"), run_sdk.get("value"))

    @patch.dict(os.environ, {}, clear=True)
    @patch("fred.fred_api.load_dotenv")
    @patch("fred.fred_api.requests.get")
    def test_missing_api_key_fails_without_request(self, get, load_dotenv):
        with self.assertRaisesRegex(FredError, "FRED_API_KEY is not set"):
            get_latest("DGS10")
        get.assert_not_called()


if __name__ == "__main__":
    unittest.main()