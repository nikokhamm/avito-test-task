from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path


def _unit_weights() -> dict[str, float]:
    return {"Goods": 1.0, "Transport": 1.0, "Realty": 1.0, "Services": 1.0}


@dataclass
class Config:
    # Пути
    train_path: str = "data/train_split.csv"
    calibration_path: str = "data/calibration.csv"
    val_path: str = "data/val.csv"
    test_path: str = "data/test.csv"
    checkpoint_root: str = "checkpoints"

    # Для каждого нового эксперимента создаём Config().
    experiment_name: str = "baseline"

    # Модель и токенизация
    model_name: str = "DeepPavlov/rubert-base-cased"
    dropout: float = 0.1
    max_length: int = 512
    use_vertical: bool = True

    # Обучение
    epochs: int = 3
    batch_size: int = 16
    freeze_encoder: bool = False
    encoder_lr: float = 2e-5
    heads_lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    seed: int = 42

    # Веса функции потерь
    presence_weight: float = 1.0
    start_weight: float = 0.5
    end_weight: float = 0.5
    presence_vertical_weights: dict[str, float] = field(default_factory=_unit_weights)
    span_vertical_weights: dict[str, float] = field(default_factory=_unit_weights)

    # Инференс
    max_span_length: int = 8
    default_threshold: float = 0.5
    thresholds: dict[str, float] = field(
        default_factory=lambda: {
            "Goods": 0.5,
            "Transport": 0.5,
            "Realty": 0.5,
            "Services": 0.5,
        }
    )

    # Загрузка данных и смешанная точность
    num_workers: int = 4
    use_amp: bool = True

    # Перекрытие соседних окон в токенах.
    window_overlap: int = 128

    def __post_init__(self) -> None:
        for name in ("epochs", "num_workers", "window_overlap"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} должно быть целым числом >= 0")
        for name in ("batch_size", "max_span_length"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} должно быть положительным целым числом")
        if type(self.max_length) is not int or self.max_length < 3:
            raise ValueError("max_length должен вмещать [CLS], текст и [SEP]")

        for name in ("dropout", "warmup_ratio", "default_threshold"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} должен быть в диапазоне [0, 1]")
        for vertical, threshold in self.thresholds.items():
            if not 0 <= threshold <= 1:
                raise ValueError(f"Порог для {vertical} должен быть в диапазоне [0, 1]")
        for name in ("presence_vertical_weights", "span_vertical_weights"):
            weights = getattr(self, name)
            if weights.keys() != _unit_weights().keys():
                raise ValueError(f"Укажи {name} для Goods, Transport, Realty и Services")
            for vertical, weight in weights.items():
                if not isfinite(weight) or weight <= 0:
                    raise ValueError(f"{name}[{vertical}] должен быть конечным числом > 0")

        for name in (
            "encoder_lr", "heads_lr", "weight_decay", "max_grad_norm",
            "presence_weight", "start_weight", "end_weight",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} должно быть конечным числом >= 0")

    def window_width(self, header_tokens: int) -> int:
        """Длина заголовка известна только после токенизации категории."""
        width = self.max_length - 2 - header_tokens  # [CLS] и [SEP]
        if not self.max_span_length - 1 <= self.window_overlap < width:
            raise ValueError(
                f"Нужно max_span_length - 1 <= window_overlap < ширины окна: "
                f"{self.max_span_length - 1} <= {self.window_overlap} < {width}"
            )
        return width

    def check_output(self, *, require_epochs: bool = False) -> Path:
        """Проверяем путь один раз перед запуском, а не при каждом replace()."""
        if require_epochs and self.epochs == 0:
            raise ValueError("Для обучения epochs должно быть положительным")
        output = Path(self.checkpoint_dir) / "best.pt"
        if output.exists():
            raise FileExistsError(f"{output} уже существует. Измени experiment_name в конфиге.")
        return output

    @property
    def checkpoint_dir(self) -> str:
        """Все эпохи одного запуска сохраняют best.pt в одной папке."""
        return str(Path(self.checkpoint_root) / self.experiment_name)
