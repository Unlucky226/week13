"""
The two networks for Project 13 (Fashion-MNIST), and everything needed to use the saved model.

    from model import load_model, predict_proba, CLASSES
    net = load_model("cnn_model.pt")
    probs = predict_proba(net, images)      # images: uint8 array (n, 28, 28), pixel values 0 to 255

Preprocessing is fixed, not fitted: pixel / 255, shape (n, 1, 28, 28). There is no scaler to save.
"""
import numpy as np
import torch
import torch.nn as nn

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class MLP(nn.Module):
    """Dense network on the flattened 784 pixels: every pixel gets its own weights."""
    def __init__(self, hidden=(256, 128), dropout=0.0):
        super().__init__()
        layers, width = [nn.Flatten()], 28 * 28
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    """Two 3x3 convolution blocks (16 and 32 filters, each followed by 2x2 max-pooling), then a small dense head.
    Input must keep its image shape (n, 1, 28, 28): flattening it first would throw away the structure."""
    def __init__(self, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 28x28 -> 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 14x14 -> 7x7
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, 10))

    def forward(self, x):
        if x.dim() != 4 or x.shape[1:] != (1, 28, 28):
            raise ValueError(f"CNN expects images of shape (n, 1, 28, 28), got {tuple(x.shape)}")
        return self.head(self.features(x))


def preprocess(images):
    """uint8 (n, 28, 28) or (n, 784) -> float tensor (n, 1, 28, 28) in [0, 1]. Fixed; nothing is fitted."""
    a = np.asarray(images, dtype=np.float32).reshape(-1, 1, 28, 28) / 255.0
    return torch.from_numpy(a)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def load_model(path, dropout=0.3):
    net = CNN(dropout=dropout)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    return net


@torch.no_grad()
def predict_proba(net, images, batch=1000):
    net.eval()
    x = preprocess(images)
    return torch.cat([torch.softmax(net(x[i:i + batch]), dim=1) for i in range(0, len(x), batch)]).numpy()
