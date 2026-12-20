from collections.abc import Mapping

import torch
import torch.nn.functional as F

from model import AvitoOutput


CONFIDENCE_METHOD = "presence_best_span"


def forward_batch(model, batch, device):
    # Убираем общий хвост правого паддинга. Индексы токенов не меняются.
    length = int(batch["attention_mask"].sum(dim=1).max())
    for key in ("input_ids", "attention_mask", "buyer_mask"):
        batch[key] = batch[key][:, :length].to(device, non_blocking=True)
    return model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        buyer_mask=batch["buyer_mask"],
    )


@torch.no_grad()
def _decode(
    outputs: AvitoOutput,
    batch: dict,
    max_span_length: int,
    *,
    with_margin: bool,
):
    """Вернуть фрагмент и вероятности presence, start, end для каждого окна."""
    start = outputs.start_logits.float()
    end = outputs.end_logits.float()
    valid = batch["buyer_mask"].to(start.device).bool()
    valid = valid & batch["attention_mask"].to(start.device).bool()

    # Для каждого начала i перебираем концы i, i+1, ..., i+width-1.
    # scores[b, i, d] = start[b, i] + end[b, i+d].
    width = min(max_span_length, start.size(1))
    end_windows = F.pad(end, (0, width - 1)).unfold(1, width, 1)
    scores = start.unsqueeze(-1) + end_windows

    # Префиксы ролей разделяют даже две последовательные реплики покупателя.
    # Первый запрещённый токен исключает и все более длинные варианты.
    blocked = F.pad(~valid, (0, width - 1), value=True).unfold(1, width, 1)
    scores.masked_fill_(blocked.cumsum(dim=-1) > 0, -torch.inf)

    best_score, best_index = scores.flatten(1).max(dim=1)
    first = best_index // width
    last = first + best_index % width
    valid_span = best_score.isfinite()

    # Оцениваем именно выбранную пару границ. Логиты вне реплик покупателя
    # уже замаскированы в AvitoModel.
    rows = torch.arange(len(first), device=start.device)
    presence = outputs.has_price_logits.float().sigmoid()
    start_probs = start.softmax(dim=-1)[rows, first]
    end_probs = end.softmax(dim=-1)[rows, last]
    presence = presence.masked_fill(~valid_span, 0.0)

    margin = None
    if with_margin:
        # Разница P(start)*P(end) двух лучших допустимых пар внутри окна.
        # У пар общий знаменатель softmax. Если второй пары нет, её вес равен 0.
        flat = scores.flatten(1)
        flat.scatter_(1, best_index[:, None], -torch.inf)
        second = flat.max(dim=1).values
        margin = start_probs * end_probs * (1 - (second - best_score).exp())
        margin = margin.masked_fill(~valid_span, 0.0)

    # Берём срез исходного текста, чтобы не потерять пробелы, регистр и валюту.
    offsets = batch["offset_mapping"]
    offset_rows = torch.arange(len(first), device=offsets.device)
    left = offsets[offset_rows, first.to(offsets.device), 0].tolist()
    right = offsets[offset_rows, last.to(offsets.device), 1].tolist()
    best_spans = [
        text[a:b] if ok and a < b else "NONE"
        for text, a, b, ok in zip(batch["text"], left, right, valid_span.tolist(), strict=True)
    ]

    return best_spans, presence, start_probs, end_probs, margin


def decode_components(
    outputs: AvitoOutput, batch: dict, max_span_length: int = 8,
) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor]:
    spans, presence, start, end, _ = _decode(outputs, batch, max_span_length, with_margin=False)
    return spans, presence, start, end


def decode_features(outputs: AvitoOutput, batch: dict, max_span_length: int):
    spans, presence, start, end, margin = _decode(outputs, batch, max_span_length, with_margin=True)
    return spans, confidence(presence, start, end), torch.stack((presence, start, end, margin), dim=1)


def confidence(presence, start, end):
    return presence * start * end


def decode_candidates(
    outputs: AvitoOutput,
    batch: dict,
    max_span_length: int = 8,
) -> tuple[list[str], torch.Tensor]:
    spans, presence, start, end = decode_components(outputs, batch, max_span_length)
    return spans, confidence(presence, start, end)


@torch.no_grad()
def decode_predictions(
    outputs: AvitoOutput,
    batch: dict,
    default_threshold: float = 0.5,
    max_span_length: int = 8,
    *,
    thresholds: Mapping[str, float] | None = None,
) -> list[str]:
    """Применить к общей уверенности заданные пороги."""
    best_spans, confidences = decode_candidates(outputs, batch, max_span_length)
    thresholds = thresholds or {}
    limits = confidences.new_tensor([
        thresholds.get(v, default_threshold) for v in batch["vertical"]
    ])
    return [
        span if keep else "NONE"
        for span, keep in zip(best_spans, (confidences >= limits).tolist(), strict=True)
    ]
