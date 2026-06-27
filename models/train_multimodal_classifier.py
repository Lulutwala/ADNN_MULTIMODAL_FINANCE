import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "master_dataset.csv"
MODEL_DIR = PROJECT_ROOT / "saved_models"
MODEL_DIR.mkdir(exist_ok=True)


class MultimodalDataset(Dataset):
    def __init__(self, dataframe, label_encoder):
        self.df = dataframe.reset_index(drop=True)
        self.label_encoder = label_encoder

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        embedding_path = PROJECT_ROOT / row["embedding_file"]
        chart_embedding = np.load(embedding_path).astype(np.float32)

        sentiment_score = np.array([row["sentiment_score"]], dtype=np.float32)

        features = np.concatenate([chart_embedding, sentiment_score])

        label = self.label_encoder.transform([row["risk_label"]])[0]

        return torch.tensor(features, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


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


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    required_cols = ["embedding_file", "sentiment_score", "risk_label"]
    df = df.dropna(subset=required_cols)

    print("Dataset size:", len(df))
    print("\nRisk label distribution:")
    print(df["risk_label"].value_counts())

    label_encoder = LabelEncoder()
    label_encoder.fit(df["risk_label"])

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["risk_label"]
    )

    train_dataset = MultimodalDataset(train_df, label_encoder)
    test_dataset = MultimodalDataset(test_df, label_encoder)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    sample_features, _ = train_dataset[0]
    input_dim = sample_features.shape[0]
    num_classes = len(label_encoder.classes_)

    print("\nInput dimension:", input_dim)
    print("Classes:", list(label_encoder.classes_))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = MultimodalRiskClassifier(input_dim, num_classes).to(device)

    train_labels_encoded = label_encoder.transform(train_df["risk_label"])

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_labels_encoded),
        y=train_labels_encoded
    )

    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    print("\nClass weights:")
    for class_name, weight in zip(label_encoder.classes_, class_weights.cpu().numpy()):
        print(f"{class_name}: {weight:.4f}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

    epochs = 15

    print("\nTraining started...")

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch + 1}/{epochs}] - Loss: {avg_loss:.4f}")

    print("\nEvaluating model...")

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            outputs = model(features)

            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    acc = accuracy_score(all_labels, all_preds)

    print("\nAccuracy:", round(acc, 4))
    print("\nClassification Report:")
    print(
        classification_report(
            all_labels,
            all_preds,
            target_names=label_encoder.classes_,
            zero_division=0
        )
    )

    torch.save(model.state_dict(), MODEL_DIR / "multimodal_risk_classifier_weighted.pt")
    np.save(MODEL_DIR / "label_classes.npy", label_encoder.classes_)

    print("\nModel saved to:")
    print(MODEL_DIR / "multimodal_risk_classifier_weighted.pt")


if __name__ == "__main__":
    main()