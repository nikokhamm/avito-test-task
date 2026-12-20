"""Дообучение всей модели после настройки линейных голов."""

from config import Config
from model import AvitoModel
from train import TRAIN


checkpoint_path = "checkpoints/rubert_tiny2_heads_calibrated/best.pt"

rubert_tiny_cfg = Config(
    experiment_name="rubert_tiny2_windows_with_ft_calibrated",
    model_name="cointegrated/rubert-tiny2",
    epochs=3,
    batch_size=8,
    max_length=512,
    window_overlap=128,
    use_vertical=True,
    max_span_length=8,
    dropout=0.1,
    encoder_lr=5e-6,
    heads_lr=2e-5,
    num_workers=0,
    thresholds={},
)

if __name__ == "__main__":
    TRAIN(rubert_tiny_cfg, model_cls=AvitoModel, checkpoint_path=checkpoint_path)
