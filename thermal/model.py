"""CPU models consuming the same causal thermal sensor windows."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

CLASSES = ["idle", "heat_load", "forced_cooling"]


def summary_features(x):
    seconds = np.arange(x.shape[-1], dtype=float)
    centered = seconds - seconds.mean()
    slopes = (x @ centered) / (centered @ centered)
    return np.concatenate((x.mean(axis=2), slopes), axis=1)


class ThermalCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv1d(channels, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(32, len(CLASSES))

    def forward(self, x):
        features = self.convolutions(x)
        return self.classifier(torch.cat([features.mean(dim=2), features[:, :, -1]], dim=1))


def normalize(windows, scaling):
    mean = np.array(scaling["mean"], dtype=np.float32)[None, :, None]
    scale = np.array(scaling["scale"], dtype=np.float32)[None, :, None]
    return (windows - mean) / scale


def predict(model, windows):
    model.eval()
    with torch.inference_mode():
        return model(torch.from_numpy(windows)).argmax(dim=1).numpy()


def configure_cpu():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def fit_models(train_x, train_y, val_x, val_y, seed):
    configure_cpu()
    torch.manual_seed(seed)
    baseline = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced", random_state=seed)
    )
    baseline.fit(summary_features(train_x), train_y)

    scaling = {"mean": train_x.mean(axis=(0, 2)).tolist(), "scale": train_x.std(axis=(0, 2)).tolist()}
    train_windows = torch.from_numpy(normalize(train_x, scaling))
    train_labels = torch.from_numpy(train_y)
    validation = normalize(val_x, scaling)
    counts = np.bincount(train_y, minlength=len(CLASSES))
    weights = torch.tensor(len(train_y) / (len(CLASSES) * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights)
    model = ThermalCNN(train_x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    best_f1 = -1.0
    for epoch in range(1, 26):
        model.train()
        for indices in torch.randperm(len(train_labels)).split(128):
            optimizer.zero_grad()
            loss = criterion(model(train_windows[indices]), train_labels[indices])
            loss.backward()
            optimizer.step()
        val_f1 = f1_score(val_y, predict(model, validation), average="macro")
        if val_f1 > best_f1:
            best_f1 = float(val_f1)
            best_epoch = epoch
            best_weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best_weights)
    return baseline, model, scaling, {"epoch": best_epoch, "macro_f1": best_f1}

