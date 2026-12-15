# Project 13: a deep network on Fashion-MNIST

Data: Fashion-MNIST (Zalando Research, MIT licence), downloaded automatically by analysis.ipynb from the official GitHub repository into a data folder (about 30 MB, so an internet connection is needed the first time).

To run: install numpy, pandas, matplotlib, scikit-learn and PyTorch (CPU is enough), keep model.py beside the notebook, and run analysis.ipynb top to bottom. It takes about 30 minutes on a 2-core CPU. It writes cnn_model.pt and model_card.json.

To use the saved model: from model import load_model, predict_proba, CLASSES; net = load_model("cnn_model.pt"); probs = predict_proba(net, images), where images is a uint8 array of shape (n, 28, 28). Preprocessing (pixel / 255) is built into predict_proba; there is no scaler to load.

Seeds: split random_state 42; network seeds 0, 1 and 2 (seed 0 for the tuning runs and the saved model); boosting random_state 42 for tuning, 0, 1 and 2 for the seed runs. No pretrained weights are used.

Files: analysis.ipynb, model.py, cnn_model.pt, model_card.json, report.md (R6 as its own section, the limitations note at the end).
