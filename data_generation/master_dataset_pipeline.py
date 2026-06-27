
import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from dotenv import load_dotenv
import os

load_dotenv()

hf_token = os.getenv("HF_TOKEN")


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_STOCK_CSV = DATA_DIR / "mmflib_stock_features.csv"
DEFAULT_NEWS_CSV = DATA_DIR / "financial_news_monthly_last_5_years.csv"
DEFAULT_CHART_DIR = PROJECT_ROOT / "charts"
DEFAULT_EMBEDDING_DIR = PROJECT_ROOT / "embeddings"
DEFAULT_OUTPUT_CSV = DATA_DIR / "master_dataset.csv"

NEWS_COLUMNS = ["published_at", "ticker", "headline"]
PRICE_COLUMNS = ["date", "ticker", "close"]
FINAL_COLUMNS = [
    "ticker",
    "date",
    "chart_path",
    "headline",
    "sentiment_label",
    "sentiment_score",
    "embedding_file",
    "future_5day_return",
    "risk_label",
]
CHART_RE = re.compile(r"^(?P<ticker>.+)_(?P<date>\d{4}-\d{2}-\d{2})\.png$")


def risk_label(future_5day_return: float) -> str:
    if future_5day_return <= -0.05:
        return "High"
    if future_5day_return >= 0.05:
        return "Low"
    return "Medium"


def collect_existing_charts(chart_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(chart_dir.glob("*.png")):
        match = CHART_RE.match(path.name)
        if not match:
            continue
        rows.append(
            {
                "ticker": match.group("ticker").upper(),
                "date": match.group("date"),
                "chart_path": os.path.relpath(path, PROJECT_ROOT),
            }
        )
    return pd.DataFrame(rows, columns=["ticker", "date", "chart_path"])


def load_news(news_csv: Path, limit: int | None = None) -> pd.DataFrame:
    news = pd.read_csv(news_csv, usecols=NEWS_COLUMNS)
    news = news.dropna(subset=NEWS_COLUMNS)
    news["date"] = (
        pd.to_datetime(news["published_at"], errors="coerce", utc=True)
        .dt.tz_localize(None)
        .dt.strftime("%Y-%m-%d")
    )
    news = news.dropna(subset=["date"])
    news["ticker"] = news["ticker"].astype(str).str.upper().str.strip()
    news["headline"] = news["headline"].astype(str).str.strip()
    news = news[news["headline"] != ""]
    news = news[["ticker", "date", "headline"]].drop_duplicates()
    if limit is not None:
        news = news.head(limit)
    return news


def build_base_dataset(news_csv: Path, chart_dir: Path, limit: int | None = None) -> pd.DataFrame:
    charts = collect_existing_charts(chart_dir)
    if charts.empty:
        raise ValueError(f"No existing chart PNG files found in {chart_dir}")

    news = load_news(news_csv, limit=limit)
    dataset = news.merge(charts, on=["ticker", "date"], how="inner")
    return dataset[["ticker", "date", "chart_path", "headline"]]


def load_prices_for_pairs(stock_csv: Path, pairs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tickers = set(pairs["ticker"].unique())
    prices_by_ticker: dict[str, list[pd.DataFrame]] = {}

    for chunk in pd.read_csv(stock_csv, usecols=PRICE_COLUMNS, chunksize=500_000):
        chunk = chunk.dropna(subset=PRICE_COLUMNS)
        chunk["ticker"] = chunk["ticker"].astype(str).str.upper().str.strip()
        chunk = chunk[chunk["ticker"].isin(tickers)]
        if chunk.empty:
            continue
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk["close"] = pd.to_numeric(chunk["close"], errors="coerce")
        chunk = chunk.dropna(subset=["date", "close"])
        for ticker, frame in chunk.groupby("ticker", sort=False):
            prices_by_ticker.setdefault(ticker, []).append(frame[["date", "close"]])

    normalized: dict[str, pd.DataFrame] = {}
    for ticker, frames in prices_by_ticker.items():
        frame = pd.concat(frames, ignore_index=True)
        frame = frame.drop_duplicates(subset=["date"], keep="last")
        frame = frame.sort_values("date").reset_index(drop=True)
        normalized[ticker] = frame
    return normalized


def future_return_5day(news_date: pd.Timestamp, price_frame: pd.DataFrame) -> float | None:
    start_pos = price_frame["date"].searchsorted(news_date, side="left")
    future_pos = start_pos + 5
    if future_pos >= len(price_frame):
        return None

    start_close = price_frame.iloc[start_pos]["close"]
    future_close = price_frame.iloc[future_pos]["close"]
    if start_close == 0 or pd.isna(start_close) or pd.isna(future_close):
        return None
    return float((future_close - start_close) / start_close)


def add_risk_labels(dataset: pd.DataFrame, stock_csv: Path) -> pd.DataFrame:
    prices_by_ticker = load_prices_for_pairs(stock_csv, dataset[["ticker", "date"]])
    returns = []

    for row in dataset.itertuples(index=False):
        price_frame = prices_by_ticker.get(row.ticker)
        if price_frame is None:
            returns.append(np.nan)
            continue
        returns.append(future_return_5day(pd.Timestamp(row.date), price_frame))

    dataset = dataset.copy()
    dataset["future_5day_return"] = returns
    dataset = dataset.dropna(subset=["future_5day_return"])
    dataset["future_5day_return"] = dataset["future_5day_return"].astype(float).round(6)
    dataset["risk_label"] = dataset["future_5day_return"].map(risk_label)
    return dataset


def add_finbert_sentiment(
    dataset: pd.DataFrame,
    model_name: str = "ProsusAI/finbert",
    batch_size: int = 32,
    local_files_only: bool = True,
) -> pd.DataFrame:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing FinBERT dependencies. Install torch and transformers in the Python environment."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        token=hf_token,
        local_files_only=local_files_only,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        token=hf_token,
        local_files_only=local_files_only,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    labels_by_headline: dict[str, tuple[str, float]] = {}
    unique_headlines = dataset["headline"].astype(str).drop_duplicates().tolist()
    print(f"Running FinBERT on {len(unique_headlines)} unique headlines...")

    with torch.no_grad():
        for start in range(0, len(unique_headlines), batch_size):
            batch = unique_headlines[start : start + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            probs = torch.softmax(model(**inputs).logits, dim=-1)
            batch_scores, batch_ids = probs.max(dim=-1)
            id2label = model.config.id2label
            for headline, idx, score in zip(batch, batch_ids.cpu(), batch_scores.cpu()):
                labels_by_headline[headline] = (id2label[int(idx)].lower(), round(float(score), 6))
            if start == 0 or start + batch_size >= len(unique_headlines) or (start // batch_size) % 50 == 0:
                print(f"  FinBERT {min(start + batch_size, len(unique_headlines))}/{len(unique_headlines)}")

    dataset = dataset.copy()
    sentiments = dataset["headline"].astype(str).map(labels_by_headline)
    dataset["sentiment_label"] = sentiments.map(lambda value: value[0])
    dataset["sentiment_score"] = sentiments.map(lambda value: value[1])
    return dataset


def add_clip_embeddings(
    dataset: pd.DataFrame,
    chart_dir: Path,
    embedding_dir: Path,
    model_name: str = "openai/clip-vit-base-patch32",
    batch_size: int = 16,
    local_files_only: bool = True,
) -> pd.DataFrame:
    try:
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModel
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing CLIP dependencies. Install torch and transformers in the Python environment."
        ) from exc

    embedding_dir.mkdir(parents=True, exist_ok=True)
    processor = CLIPImageProcessor.from_pretrained(
        model_name,
        token=hf_token,
        local_files_only=local_files_only,
    )
    model = CLIPVisionModel.from_pretrained(
        model_name,
        token=hf_token,
        local_files_only=local_files_only,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    rows = dataset.to_dict("records")
    embedding_files = [embedding_path_for_row(row, embedding_dir) for row in rows]
    unique_outputs: dict[Path, dict] = {}
    for row, path in zip(rows, embedding_files):
        unique_outputs.setdefault(path, row)
    missing = [(row, path) for path, row in unique_outputs.items() if not path.exists()]
    print(f"Running CLIP on {len(missing)} missing chart embeddings ({len(unique_outputs)} unique charts)...")

    with torch.no_grad():
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            images = []
            for row, _ in batch:
                image_path = PROJECT_ROOT / row["chart_path"]
                if not image_path.exists():
                    image_path = chart_dir / Path(row["chart_path"]).name
                images.append(Image.open(image_path).convert("RGB"))

            inputs = processor(images=images, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            embeds = model(**inputs).pooler_output
            embeds = torch.nn.functional.normalize(embeds, p=2, dim=-1).cpu().numpy()
            for (_, output_path), embedding in zip(batch, embeds):
                np.save(output_path, embedding.astype(np.float32))
            if start == 0 or start + batch_size >= len(missing) or (start // batch_size) % 50 == 0:
                print(f"  CLIP {min(start + batch_size, len(missing))}/{len(missing)}")

    dataset = dataset.copy()
    dataset["embedding_file"] = [os.path.relpath(path, PROJECT_ROOT) for path in embedding_files]
    return dataset


def embedding_path_for_row(row: dict, embedding_dir: Path) -> Path:
    return embedding_dir / f"{row['ticker']}_{row['date']}.npy"


def build_master_dataset(args: argparse.Namespace) -> int:
    print("Building base chart/headline dataset...")
    dataset = build_base_dataset(args.news_csv, args.chart_dir, limit=args.limit)
    print(f"Matched {len(dataset)} chart/headline rows before risk filtering.")
    print("Adding future 5-day returns and risk labels...")
    dataset = add_risk_labels(dataset, args.stock_csv)
    print(f"Kept {len(dataset)} rows after risk filtering.")
    if args.max_rows is not None:
        dataset = dataset.head(args.max_rows)
    dataset = add_finbert_sentiment(
        dataset,
        model_name=args.finbert_model,
        batch_size=args.sentiment_batch_size,
        local_files_only=not args.allow_downloads,
    )
    dataset = add_clip_embeddings(
        dataset,
        chart_dir=args.chart_dir,
        embedding_dir=args.embedding_dir,
        model_name=args.clip_model,
        batch_size=args.embedding_batch_size,
        local_files_only=not args.allow_downloads,
    )

    dataset = dataset[FINAL_COLUMNS].sort_values(["ticker", "date", "headline"])
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.output_csv, index=False)
    return len(dataset)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build master_dataset.csv from existing charts, news, FinBERT, CLIP, and 5-day risk labels."
    )
    parser.add_argument("--stock-csv", type=Path, default=DEFAULT_STOCK_CSV)
    parser.add_argument("--news-csv", type=Path, default=DEFAULT_NEWS_CSV)
    parser.add_argument("--chart-dir", type=Path, default=DEFAULT_CHART_DIR)
    parser.add_argument("--embedding-dir", type=Path, default=DEFAULT_EMBEDDING_DIR)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--finbert-model", default="ProsusAI/finbert")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--sentiment-batch-size", type=int, default=32)
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="Optional news row limit for smoke tests.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional output row cap for smoke tests.")
    parser.add_argument(
        "--allow-downloads",
        action="store_true",
        help="Allow Hugging Face model downloads instead of requiring local cache.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    row_count = build_master_dataset(args)
    print(f"Saved {row_count} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
