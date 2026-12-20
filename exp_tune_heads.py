"""Дообучение трёх линейных голов AvitoModel на всех вертикалях."""

from config import Config
from model import AvitoModel
from train import TRAIN


checkpoint_path = "checkpoints/rubert_tiny2_windows_weighted_from_base_calibrated/best.pt"
cfg = Config(
    experiment_name="rubert_tiny2_heads_calibrated",
    freeze_encoder=True,
    epochs=10,
    batch_size=8,
    heads_lr=1e-4,
    warmup_ratio=0.05,
    dropout=0.1,
    num_workers=0,
)

if __name__ == "__main__":
    TRAIN(cfg, model_cls=AvitoModel, checkpoint_path=checkpoint_path)
