import sys
from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fred.fred_api import get_series, get_series_info

def main() -> None:
    """Plot US corporate option-adjusted spreads by rating and save the chart."""
    series_ids = "BAMLC0A1CAAA", "BAMLC0A2CAA", "BAMLC0A3CA", "BAMLC0A4CBBB", "BAMLC0A0CM"

    # Name each column after its FRED series title for the plot legend.
    series = [
        get_series(series_id).rename(get_series_info(series_id)["title"])
        for series_id in series_ids
    ]
    curves: pd.DataFrame = pd.concat(series, axis=1)
    curves = curves.dropna()

    print(curves)

    fig, ax = plt.subplots(layout="constrained")
    ax.set_title("US Corporate OAS by Rating")
    ax.set_xlabel("Date")
    ax.set_ylabel("Option-adjusted spread (%)")
    ax.plot(curves, label=curves.columns)
    ax.tick_params("x", rotation=45)
    ax.grid(alpha=0.4)
    fig.legend(loc="outside lower center")
    plt.savefig(PROJECT_ROOT / "spreads" / "spreads.png")
    plt.show()

if __name__ == '__main__':
    main()
