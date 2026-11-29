"""Public SentencePiece tokenizer used by the official OpenPI implementation.

Source: Physical-Intelligence/openpi src/openpi/models/tokenizer.py.
The Google-published tokenizer is fetched independently of gated model weights.
"""

import hashlib
import urllib.request
from pathlib import Path

TOKENIZER_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
TOKENIZER_SHA256 = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


def tokenizer_path(directory):
    path = Path(directory) / "paligemma_tokenizer.model"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == TOKENIZER_SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(TOKENIZER_URL, timeout=60) as response:
        value = response.read(16 * 1024 * 1024)
    if hashlib.sha256(value).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("Published OpenPI tokenizer did not match its pinned checksum")
    pending = path.with_suffix(".download")
    pending.write_bytes(value)
    pending.replace(path)
    return path


class OpenPiTokenizer:
    """Adapt canonical SentencePiece/BOS/padding to LeRobot's tokenizer call."""

    def __init__(self, directory):
        import sentencepiece

        self.processor = sentencepiece.SentencePieceProcessor(
            model_file=str(tokenizer_path(directory))
        )

    def __call__(
        self, text, *, max_length, truncation, padding, padding_side="right", return_tensors="pt"
    ):
        import torch

        if return_tensors != "pt" or padding_side not in ("right", "left"):
            raise ValueError("Unsupported tokenizer tensor or padding convention")
        strings = [text] if isinstance(text, str) else text
        tokens = [self.processor.encode(value, add_bos=True) for value in strings]
        if truncation:
            tokens = [value[:max_length] for value in tokens]
        length = max_length if padding == "max_length" else max(map(len, tokens))
        if any(len(value) > length for value in tokens):
            raise ValueError("Text exceeds tokenizer budget")
        ids, masks = [], []
        for value in tokens:
            missing = length - len(value)
            pads = [self.processor.pad_id()] * missing
            ids.append(value + pads if padding_side == "right" else pads + value)
            masks.append(
                [1] * len(value) + [0] * missing
                if padding_side == "right"
                else [0] * missing + [1] * len(value)
            )
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }
