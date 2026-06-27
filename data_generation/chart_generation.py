import argparse
import os
from pathlib import Path

import pandas as pd

try:
    import mplfinance as mpf
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing dependency: mplfinance. Install it with: pip install mplfinance pandas"
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_STOCK_CSV = DATA_DIR / "mmflib_stock_features.csv"
DEFAULT_NEWS_CSV = DATA_DIR / "financial_news_monthly_last_5_years.csv"
DEFAULT_CHART_DIR = PROJECT_ROOT / "charts"
DEFAULT_OUTPUT_CSV = DATA_DIR / "multimodal_news_chart_dataset.csv"

PRICE_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "volume"]
NEWS_COLUMNS = ["published_at", "ticker", "headline"]
MPF_COLUMNS = {
    "open": "Open",
    "high": "High",
    "low": "Low",
    "close": "Close",
    "volume": "Volume",
}
CHART_FIGSIZE = (10, 5)
CHART_DPI = 200
VISION_MODEL_STYLE = mpf.make_mpf_style(
    base_mpf_style="yahoo",
    gridstyle="",
    rc={"axes.grid": False},
)


def risk_label(future_5day_return: float) -> str:
    if future_5day_return <= -0.05:
        return "High Risk"
    if future_5day_return >= 0.05:
        return "Low Risk"
    return "Medium Risk"


def load_prices(stock_csv: Path) -> dict[str, pd.DataFrame]:
    prices = pd.read_csv(stock_csv, usecols=PRICE_COLUMNS)
    prices = prices.dropna(subset=PRICE_COLUMNS)
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    prices = prices.dropna(subset=["date"])
    prices["ticker"] = prices["ticker"].astype(str).str.upper().str.strip()

    for column in ["open", "high", "low", "close", "volume"]:
        prices[column] = pd.to_numeric(prices[column], errors="coerce")
    prices = prices.dropna(subset=["open", "high", "low", "close", "volume"])

    grouped = {}
    for ticker, frame in prices.sort_values(["ticker", "date"]).groupby("ticker", sort=False):
        frame = frame.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        grouped[ticker] = frame
    return grouped


def generate_chart(
    ticker: str,
    news_date: pd.Timestamp,
    price_frame: pd.DataFrame,
    chart_dir: Path,
    overwrite: bool = False,
) -> str | None:
    end_pos = price_frame["date"].searchsorted(news_date, side="left")
    chart_window = price_frame.iloc[max(0, end_pos - 60):end_pos].copy()
    if len(chart_window) < 60:
        return None

    image_filename = f"{ticker}_{news_date.strftime('%Y-%m-%d')}.png"
    image_path = chart_dir / image_filename
    if image_path.exists() and not overwrite:
        return os.path.relpath(image_path, PROJECT_ROOT)

    chart_data = chart_window.rename(columns=MPF_COLUMNS)
    chart_data = chart_data.set_index("date")[["Open", "High", "Low", "Close", "Volume"]]
    chart_data.index.name = "Date"

    mpf.plot(
        chart_data,
        type="candle",
        volume=True,
        style=VISION_MODEL_STYLE,
        figsize=CHART_FIGSIZE,
        axisoff=True,
        tight_layout=False,
        savefig=dict(fname=str(image_path), dpi=CHART_DPI),
    )
    return os.path.relpath(image_path, PROJECT_ROOT)


def future_return_5day(news_date: pd.Timestamp, price_frame: pd.DataFrame) -> float | None:
    start_pos = price_frame["date"].searchsorted(news_date, side="left")
    future_pos = start_pos + 5
    if future_pos >= len(price_frame):
        return None

    start_close = price_frame.iloc[start_pos]["close"]
    future_close = price_frame.iloc[future_pos]["close"]
    if start_close == 0 or pd.isna(start_close) or pd.isna(future_close):
        return None
    return (future_close - start_close) / start_close


def build_dataset(
    stock_csv: Path,
    news_csv: Path,
    chart_dir: Path,
    output_csv: Path,
    limit: int | None = None,
    overwrite_charts: bool = True,
) -> int:
    chart_dir.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    prices_by_ticker = load_prices(stock_csv)

    news = pd.read_csv(news_csv, usecols=NEWS_COLUMNS)
    news = news.dropna(subset=NEWS_COLUMNS)
    news["date"] = pd.to_datetime(news["published_at"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    news = news.dropna(subset=["date"])
    news["ticker"] = news["ticker"].astype(str).str.upper().str.strip()
    if limit is not None:
        news = news.head(limit)

    rows = []
    chart_cache: dict[tuple[str, pd.Timestamp], str | None] = {}

    for row in news.itertuples(index=False):
        price_frame = prices_by_ticker.get(row.ticker)
        if price_frame is None:
            continue

        cache_key = (row.ticker, row.date)
        if cache_key not in chart_cache:
            chart_cache[cache_key] = generate_chart(
                row.ticker,
                row.date,
                price_frame,
                chart_dir,
                overwrite=overwrite_charts,
            )
        chart_path = chart_cache[cache_key]
        if chart_path is None:
            continue

        return_5day = future_return_5day(row.date, price_frame)
        if return_5day is None:
            continue

        rows.append({
            "ticker": row.ticker,
            "date": row.date.strftime("%Y-%m-%d"),
            "chart_path": chart_path,
            "headline": row.headline,
            "future_5day_return": round(float(return_5day), 6),
            "risk_label": risk_label(float(return_5day)),
        })

    dataset = pd.DataFrame(
        rows,
        columns=[
            "ticker",
            "date",
            "chart_path",
            "headline",
            "future_5day_return",
            "risk_label",
        ],
    )
    dataset.to_csv(output_csv, index=False)
    return len(dataset)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate candlestick+volume chart images and a multimodal news dataset."
    )
    parser.add_argument("--stock-csv", type=Path, default=DEFAULT_STOCK_CSV)
    parser.add_argument("--news-csv", type=Path, default=DEFAULT_NEWS_CSV)
    parser.add_argument("--chart-dir", type=Path, default=DEFAULT_CHART_DIR)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--limit", type=int, default=None, help="Optional number of news rows to process.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing chart images instead of replacing them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    row_count = build_dataset(
        stock_csv=args.stock_csv,
        news_csv=args.news_csv,
        chart_dir=args.chart_dir,
        output_csv=args.output_csv,
        limit=args.limit,
        overwrite_charts=not args.skip_existing,
    )
    print(f"Saved {row_count} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
