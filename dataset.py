import torch
import csv
import json
from pathlib import Path

from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


VERTICAL_NAMES = {
    "Goods": "Товары",
    "Transport": "Транспорт",
    "Realty": "Недвижимость",
    "Services": "Услуги",
}


class AvitoDataset(Dataset):
    """Один диалог на пример. end_position — индекс последнего токена цены включительно."""

    def __init__(
        self,
        csv_path: str | Path,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
        use_vertical: bool = True,
    ):
        if not tokenizer.is_fast:
            raise ValueError("Для offset_mapping нужен быстрый токенизатор (use_fast=True).")

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.use_vertical = use_vertical
        with open(csv_path, encoding="utf-8-sig", newline="") as file:
            self.rows = list(csv.DictReader(file))

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def prepare_dialog(
        payload: str, vertical: str | None = None
    ) -> tuple[str, list[tuple[int, int]]]:
        """Интервалы [start, end) включают только текст реплик покупателя."""
        lines = []
        buyer_spans = []
        cursor = 0

        if vertical is not None:
            header = f"Категория: {VERTICAL_NAMES[vertical]}"
            lines.append(header)
            cursor = len(header) + 1  # учитываем перенос строки после категории

        for message in json.loads(payload):
            prefix = "Продавец: " if message["side"] else "Покупатель: "
            line = prefix + message["text"]
            if not message["side"]:
                buyer_spans.append((cursor + len(prefix), cursor + len(line)))
            lines.append(line)
            cursor += len(line) + 1  # перенос строки между сообщениями

        return "\n".join(lines), buyer_spans

    @staticmethod
    def find_target(
        text: str,
        target: str,
        buyer_spans: list[tuple[int, int]],
        offsets: list[tuple[int, int]],
    ) -> tuple[int, int]:
        """Ищем точное совпадение в одной реплике, целиком попавшее в окно."""
        if target == "NONE" or not target:
            return -100, -100

        token_starts = {a: i for i, (a, b) in enumerate(offsets) if a < b}
        token_ends = {b: i for i, (a, b) in enumerate(offsets) if a < b}

        for left, right in buyer_spans:
            start = text.find(target, left, right)
            while start != -1:
                end = start + len(target)
                # Например, "500" не должно совпасть с частью "1500".
                inside_number = (
                    start > left and text[start - 1].isdigit() and target[0].isdigit()
                ) or (
                    end < right and text[end].isdigit() and target[-1].isdigit()
                )
                if not inside_number and start in token_starts and end in token_ends:
                    return token_starts[start], token_ends[end]
                start = text.find(target, start + 1, right)

        # Цена обрезана или разметка не совпадает с исходным текстом.
        return -100, -100

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        vertical = row["vertical"] if self.use_vertical else None
        text, buyer_spans = self.prepare_dialog(row["payload"], vertical)
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_offsets_mapping=True,
        )
        offsets = encoded["offset_mapping"]
        buyer_mask = [
            start < end and any(left <= start and end <= right for left, right in buyer_spans)
            for start, end in offsets
        ]

        item = {
            "chat_id": row["chat_id"],
            "vertical": row["vertical"],
            "text": text,
            "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
            "buyer_mask": torch.tensor(buyer_mask, dtype=torch.bool),
            "offset_mapping": torch.tensor(offsets, dtype=torch.long),
        }

        # В test.csv нет разметки.
        if "target" in row:
            target = row["target"]
            start, end = self.find_target(text, target, buyer_spans, offsets)
            item["target"] = target
            item["has_price"] = torch.tensor(float(target != "NONE"))
            item["start_position"] = torch.tensor(start, dtype=torch.long)
            item["end_position"] = torch.tensor(end, dtype=torch.long)

        return item

def ranges(size, cfg, header_tokens):
    """Полуоткрытые интервалы тела диалога, без лишнего окна в конце."""
    width = cfg.window_width(header_tokens)
    for left in range(0, max(size, 1), width - cfg.window_overlap):
        right = min(left + width, size)
        yield left, right
        if right == size:
            break


class WindowDataset(AvitoDataset):
    """Один индекс соответствует одному окну. В каждом окне повторяем категорию."""

    def __init__(self, path, tokenizer, cfg, *, training=False):
        super().__init__(path, tokenizer, cfg.max_length, cfg.use_vertical)
        self.cfg = cfg
        self.windows = []
        self.skipped = 0
        for row in self.rows:
            windows = self.split(row)
            # Эталон не найден ни в одной реплике покупателя. Не учим ложному NONE.
            if training and row["target"] != "NONE" and all(w["start"] < 0 for w in windows):
                self.skipped += 1
                continue
            self.windows.extend(windows)

    def split(self, row):
        category = row["vertical"] if self.use_vertical else None
        text, buyers = self.prepare_dialog(row["payload"], category)
        enc = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        header_end = len(text.partition("\n")[0]) if category else 0
        header = sum(a < header_end for a, _ in offsets)
        mask = [a < b and any(lo <= a and b <= hi for lo, hi in buyers) for a, b in offsets]
        windows = []
        for lo, hi in ranges(len(ids) - header, self.cfg, header):
            lo += header
            hi += header
            # Абсолютные позиции в исходном тексте сохраняют исходное написание цены.
            mapping = [(0, 0)] + offsets[:header] + offsets[lo:hi] + [(0, 0)]
            start, end = self.find_target(text, row.get("target", "NONE"), buyers, mapping)
            windows.append(
                {
                    "row": row,
                    "text": text,
                    "offsets": mapping,
                    "ids": [self.tokenizer.cls_token_id]
                    + ids[:header]
                    + ids[lo:hi]
                    + [self.tokenizer.sep_token_id],
                    "mask": [False] * (1 + header) + mask[lo:hi] + [False],
                    "start": start,
                    "end": end,
                }
            )
        return windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        w = self.windows[idx]
        row = w["row"]
        n = len(w["ids"])
        pad = self.max_length - n
        item = {
            "chat_id": row["chat_id"],
            "vertical": row["vertical"],
            "text": w["text"],
            "input_ids": torch.tensor(w["ids"] + [self.tokenizer.pad_token_id] * pad),
            "attention_mask": torch.tensor([1] * n + [0] * pad),
            "buyer_mask": torch.tensor(w["mask"] + [False] * pad),
            "offset_mapping": torch.tensor(w["offsets"] + [(0, 0)] * pad),
        }
        if "target" in row:
            # Эталон для метрики общий, метки для loss относятся только к этому окну.
            item.update(
                target=row["target"],
                has_price=torch.tensor(float(w["start"] >= 0)),
                start_position=torch.tensor(w["start"]),
                end_position=torch.tensor(w["end"]),
            )
        return item
    
