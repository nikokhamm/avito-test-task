"""Обучение RuBERT-tiny2 с одной MLP для наличия цены, скользящим окном и весами категорий."""

from config import Config
from model import AvitoModelOneMLP
from train import TRAIN

checkpoint_path = None

mlp_cfg = Config(
    experiment_name="rubert_tiny2_windows_onemlp_weighted_presence_and_span_3",
    train_path="data/train_split.csv",
    calibration_path="data/calibration.csv",
    model_name="cointegrated/rubert-tiny2",
    epochs=3,
    presence_weight=2.0,
    start_weight=1.0,
    end_weight=1.0,
    batch_size=8,
    encoder_lr=2e-5,
    heads_lr=1e-4,
    max_length=512,
    window_overlap=128,
    use_vertical=True,
    max_span_length=8,
    num_workers=0,
    thresholds={},
    # sqrt(N_max / N_category) по диалогам с ценой в train_split.csv.
    presence_vertical_weights={
        "Goods": 1.24,
        "Transport": 1.00,
        "Realty": 1.49,
        "Services": 2.30,
    },
    span_vertical_weights={
        "Goods": 1.24,
        "Transport": 1.00,
        "Realty": 1.49,
        "Services": 2.30,
    },
)

if __name__ == "__main__":
    TRAIN(mlp_cfg, model_cls=AvitoModelOneMLP, checkpoint_path=checkpoint_path)
