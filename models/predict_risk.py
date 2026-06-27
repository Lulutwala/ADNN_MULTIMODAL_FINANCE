import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "master_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "saved_models" / "multimodal_risk_classifier_weighted.pt"
LABEL_PATH = PROJECT_ROOT / "saved_models" / "label_classes.npy"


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


def generate_explanation(risk, sentiment_label, sentiment_score):
    if risk == "High":
        return (
            f"Risk Level: HIGH\n"
            f"The model detected patterns associated with elevated downside risk. "
            f"The news sentiment is {sentiment_label} "
            f"(confidence {sentiment_score:.2f}), which contributes to a more cautious outlook."
        )

    elif risk == "Low":
        return (
            f"Risk Level: LOW\n"
            f"The model detected patterns associated with stable or positive performance. "
            f"The news sentiment is {sentiment_label} "
            f"(confidence {sentiment_score:.2f}), supporting a lower-risk assessment."
        )

    else:
        return (
            f"Risk Level: MEDIUM\n"
            f"The model found mixed signals in the chart and news data. "
            f"The news sentiment is {sentiment_label} "
            f"(confidence {sentiment_score:.2f}), suggesting moderate uncertainty."
        )


def main():

    df = pd.read_csv(DATA_PATH)

    classes = np.load(LABEL_PATH, allow_pickle=True)

    label_encoder = LabelEncoder()
    label_encoder.classes_ = classes

    sample = df.sample(1).iloc[0]

    embedding_path = PROJECT_ROOT / sample["embedding_file"]

    embedding = np.load(embedding_path).astype(np.float32)

    sentiment_score = np.array(
        [sample["sentiment_score"]],
        dtype=np.float32
    )

    features = np.concatenate(
        [embedding, sentiment_score]
    )

    input_dim = len(features)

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

    x = torch.tensor(
        features,
        dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():
        prediction = model(x)

    predicted_class = torch.argmax(
        prediction,
        dim=1
    ).item()

    risk_label = label_encoder.inverse_transform(
        [predicted_class]
    )[0]

    print("\n========================")
    print("FIN-VISION DEMO")
    print("========================\n")

    print("Ticker:")
    print(sample["ticker"])

    print("\nDate:")
    print(sample["date"])

    print("\nHeadline:")
    print(sample["headline"])

    print("\nSentiment:")
    print(sample["sentiment_label"])
    print(f"Score: {sample['sentiment_score']:.3f}")

    print("\nPredicted Risk:")
    print(risk_label)

    print("\nExplanation:")
    print(
        generate_explanation(
            risk_label,
            sample["sentiment_label"],
            sample["sentiment_score"]
        )
    )

    print("\nActual Risk Label:")
    print(sample["risk_label"])


if __name__ == "__main__":
    main()