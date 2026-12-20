"""Выбор окна для каждого диалога и калибровка порогов по категориям."""

from collections import Counter
from dataclasses import dataclass

import torch
from tqdm.auto import tqdm

from dataset import VERTICAL_NAMES
from inference import decode_candidates, decode_features, forward_batch


@dataclass
class Predictions:
    spans: list[str]
    confidences: torch.Tensor
    targets: list[str] | None
    verticals: list[str]
    features: list[list[float]] | None = None


@torch.no_grad()
def collect_predictions(model, loader, device, config, *, with_features=False) -> Predictions:
    """Оставляем одно предсказание с максимальной уверенностью на диалог."""
    model.eval()
    best = {}
    for batch in tqdm(loader, desc="Inference"):
        outputs = forward_batch(model, batch, device)
        if with_features:
            spans, scores, features = decode_features(outputs, batch, config.max_span_length)
            window_features = features.cpu().tolist()
        else:
            spans, scores = decode_candidates(outputs, batch, config.max_span_length)
            window_features = [None] * len(spans)
        for chat_id, span, score, feature in zip(
            batch["chat_id"], spans, scores.cpu().tolist(), window_features, strict=True
        ):
            if span == "NONE":
                score = 0.0
            if chat_id not in best or score > best[chat_id][1]:
                best[chat_id] = (span, score, feature)

    rows = loader.dataset.rows
    expected = {r["chat_id"] for r in rows}
    if not rows or len(expected) != len(rows) or best.keys() != expected:
        raise ValueError("Для каждого уникального диалога нужно хотя бы одно окно")
    spans, values, features = zip(*(best[row["chat_id"]] for row in rows))
    return Predictions(
        spans=list(spans),
        confidences=torch.tensor(values, dtype=torch.float32),
        targets=[row["target"] for row in rows] if "target" in rows[0] else None,
        verticals=[row["vertical"] for row in rows],
        features=list(features) if with_features else None,
    )


def compute_metrics(
    predictions: list[str],
    targets: list[str],
    verticals: list[str],
    VERTICALS = ("Goods", "Transport", "Realty", "Services"),
) -> dict[str, float]:
    """
    F1 по точному совпадению цены и Macro-F1 по четырём категориям.

    Все три списка должны идти в одном порядке по диалогам.
    Если в категории нет ни предсказанных, ни эталонных цен, её F1 равен 0.
    """
    predicted = Counter()
    actual = Counter()
    correct = Counter()

    for pred, target, vertical in zip(predictions, targets, verticals):
        if pred != "NONE":
            predicted[vertical] += 1
        if target != "NONE":
            actual[vertical] += 1
        if pred == target and target != "NONE":
            correct[vertical] += 1

    scores = {}
    for vertical in VERTICALS:
        denominator = predicted[vertical] + actual[vertical]
        scores[vertical] = 2 * correct[vertical] / denominator if denominator else 0.0

    scores["macro_f1"] = sum(scores.values()) / len(VERTICALS)
    return scores


def tune_thresholds(predictions: Predictions, config):
    """Ищем лучший порог для каждой категории независимо на калибровочной выборке."""
    confidences = predictions.confidences
    best_spans = predictions.spans
    targets = predictions.targets
    if targets is None:
        raise ValueError("Для калибровки нужна колонка target")
    verticals = predictions.verticals
    thresholds = {}
    grid = [i / 100 for i in range(1, 100)]

    for vertical in VERTICAL_NAMES:
        indices = [i for i, v in enumerate(verticals) if v == vertical]
        default = config.thresholds.get(vertical, config.default_threshold)
        if not indices:
            thresholds[vertical] = default
            continue

        # В случае равного F1 предпочитаем порог, ближайший к исходному.
        candidates = sorted([default, *grid], key=lambda t: abs(t - default))
        limits = confidences.new_tensor(candidates)
        selected = confidences[indices, None] >= limits[None, :]
        valid = torch.tensor([best_spans[i] != "NONE" for i in indices])
        exact = torch.tensor([best_spans[i] == targets[i] for i in indices])

        # F1 = 2C / (P + T). Столбцы соответствуют разным порогам.
        predicted = selected & valid[:, None]
        correct = (predicted & exact[:, None]).sum(dim=0)
        actual = sum(targets[i] != "NONE" for i in indices)
        denominator = predicted.sum(dim=0) + actual
        f1 = 2 * correct.double() / denominator.clamp_min(1)
        thresholds[vertical] = candidates[f1.argmax().item()]

    return thresholds, evaluate(predictions, thresholds)


def apply_thresholds(predictions: Predictions, thresholds: dict[str, float]) -> list[str]:
    scores = predictions.confidences
    limits = scores.new_tensor([thresholds[v] for v in predictions.verticals])
    return [
        span if keep else "NONE"
        for span, keep in zip(predictions.spans, (scores >= limits).tolist(), strict=True)
    ]


def evaluate(predictions: Predictions, thresholds: dict[str, float]):
    """Оценка на фиксированных порогах без подбора по целевым значениям."""
    if predictions.targets is None:
        raise ValueError("Для оценки нужна колонка target")
    answers = apply_thresholds(predictions, thresholds)
    return compute_metrics(answers, predictions.targets, predictions.verticals)


def print_metrics(thresholds, metrics):
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    for vertical, threshold in thresholds.items():
        print(f"  {vertical}: F1={metrics[vertical]:.4f}, threshold={threshold:.3f}")
