import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from fastapi import FastAPI, Request, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from pydantic import BaseModel
from sklearn.preprocessing import LabelEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "master_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "saved_models" / "multimodal_risk_classifier_weighted.pt"
LABEL_PATH = PROJECT_ROOT / "saved_models" / "label_classes.npy"


app = FastAPI(title="Fin-Vision API")

templates = Jinja2Templates(directory=str(PROJECT_ROOT / "templates"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    message: str


class MultimodalRiskClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.network(x)


df = pd.read_csv(DATA_PATH)

classes = np.load(LABEL_PATH, allow_pickle=True)

label_encoder = LabelEncoder()
label_encoder.classes_ = classes

sample_embedding = np.load(PROJECT_ROOT / df.iloc[0]["embedding_file"])
input_dim = len(sample_embedding) + 1

model = MultimodalRiskClassifier(
    input_dim=input_dim,
    num_classes=len(classes)
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu"
    )
)

model.eval()


def extract_ticker(message: str):
    message = message.upper()
    possible_tickers = df["ticker"].unique()

    for ticker in possible_tickers:
        if re.search(rf"\b{ticker}\b", message):
            return ticker

    return None


def make_explanation(
    risk,
    ticker,
    headline,
    sentiment_label,
    sentiment_score
):
    return (
        f"For {ticker}, the model predicts {risk} risk. "
        f"The latest matched news headline is: '{headline}'. "
        f"FinBERT classified the news as {sentiment_label} "
        f"with confidence {sentiment_score:.2f}. "
        f"The final risk prediction combines this news sentiment with the "
        f"CLIP visual embedding extracted from the stock candlestick chart."
    )


def run_prediction(message: str):
    ticker = extract_ticker(message)

    if ticker is None:
        return {
            "error": "Ticker not found in dataset. Try asking about AAPL, TSLA, MSFT, etc."
        }

    ticker_rows = df[df["ticker"] == ticker].sort_values("date")

    if ticker_rows.empty:
        return {
            "error": f"No data found for {ticker}"
        }

    sample = ticker_rows.iloc[-1]

    embedding = np.load(
        PROJECT_ROOT / sample["embedding_file"]
    ).astype(np.float32)

    sentiment_score = np.array(
        [sample["sentiment_score"]],
        dtype=np.float32
    )

    features = np.concatenate(
        [embedding, sentiment_score]
    )

    x = torch.tensor(
        features,
        dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():
        output = model(x)
        probs = torch.softmax(output, dim=1).numpy()[0]
        pred_idx = int(np.argmax(probs))

    predicted_risk = label_encoder.inverse_transform(
        [pred_idx]
    )[0]

    return {
        "ticker": ticker,
        "date": sample["date"],
        "headline": sample["headline"],
        "sentiment_label": sample["sentiment_label"],
        "sentiment_score": float(sample["sentiment_score"]),
        "predicted_risk": predicted_risk,
        "confidence": float(probs[pred_idx]),
        "actual_risk_label": sample["risk_label"],
        "explanation": make_explanation(
            predicted_risk,
            ticker,
            sample["headline"],
            sample["sentiment_label"],
            sample["sentiment_score"],
        ),
    }


@app.get("/", response_class=HTMLResponse)
async def homepage(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "result": None
        }
    )


@app.post("/web_predict", response_class=HTMLResponse)
async def web_predict(
    request: Request,
    ticker: str = Form(...)
):
    result = run_prediction(f"Analyze {ticker}")

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "result": result
        }
    )


@app.get("/api")
def api_home():
    return {
        "message": "Fin-Vision API is running"
    }


@app.get("/tickers")
def get_tickers():
    return {
        "tickers": sorted(df["ticker"].unique().tolist())
    }


@app.post("/predict")
def predict(request: QueryRequest):
    return run_prediction(request.message)