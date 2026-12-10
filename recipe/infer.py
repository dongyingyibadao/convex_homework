"""Offline GPT-2 byte-pair tokenization and autoregressive text generation."""
import argparse
from collections.abc import Iterator
from functools import lru_cache
import json
from pathlib import Path
from unicodedata import category

import torch

from model import Config, Model


def character_class(ch):
    if ch.isspace() and ch not in "\x1c\x1d\x1e\x1f":
        return "space"
    group = category(ch)[0]
    return group if group in ("L", "N") else "symbol"


def pieces(text: str) -> Iterator[str]:
    """Apply the GPT-2 letter, number, punctuation and whitespace pattern."""
    index = 0
    while index < len(text):
        start = index
        contraction = next((c for c in ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")
                            if text.startswith(c, index)), None)
        if contraction:
            index += len(contraction)
        else:
            if (text[index] == " " and index + 1 < len(text)
                    and character_class(text[index + 1]) != "space"):
                index += 1
            group = character_class(text[index])
            index += 1
            while index < len(text) and character_class(text[index]) == group:
                index += 1
            # Before a new word, the final blank of a whitespace run starts a new piece.
            if group == "space" and index < len(text) and index - start > 1:
                index -= 1
        yield text[start:index]


class Tokenizer:
    def __init__(self, directory):
        self.vocab = json.loads((directory / "encoder.json").read_text(encoding="utf-8"))
        self.id_to_piece = {v: k for k, v in self.vocab.items()}
        rows = (directory / "vocab.bpe").read_text(encoding="utf-8").splitlines()
        self.ranks = {tuple(row.split()): rank for rank, row in enumerate(rows[1:])}
        literal = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        self.byte_map = {i: chr(i) for i in literal}
        for offset, i in enumerate(sorted(set(range(256)) - literal)):
            self.byte_map[i] = chr(256 + offset)
        self.inverse_byte = {v: k for k, v in self.byte_map.items()}
        self.eos = self.vocab["<|endoftext|>"]

    @lru_cache(maxsize=8192)
    def encode_piece(self, text):
        symbols = [self.byte_map[b] for b in text.encode("utf-8")]
        while len(symbols) > 1:
            pairs = zip(symbols, symbols[1:])
            best = min(pairs, key=lambda pair: self.ranks.get(pair, float("inf")))
            if best not in self.ranks:
                break
            merged = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == best:
                    merged.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return tuple(self.vocab[symbol] for symbol in symbols)

    def encode(self, text):
        return [i for token in pieces(text) for i in self.encode_piece(token)]

    def decode(self, ids):
        raw = "".join(self.id_to_piece[i] for i in ids)
        return bytes(self.inverse_byte[ch] for ch in raw).decode("utf-8", errors="replace")


def load_model(directory, device):
    directory = Path(directory)
    config = Config(**json.loads((directory / "config.json").read_text(encoding="utf-8")))
    config.attention_backend = "aten"
    with torch.device("meta"):
        model = Model(config)
    state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--log-probs", action="store_true", help="Print all next-token log probabilities in token ID order")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.max_new_tokens < 0 or args.temperature < 0:
        parser.error("max-new-tokens and temperature must be nonnegative")
    device = torch.device(args.device)
    model = load_model(args.model_dir, device)
    tokenizer = Tokenizer(args.model_dir / "tokenizer")
    prompt = tokenizer.encode(args.prompt)
    context = torch.tensor([prompt or [tokenizer.eos]], device=device)
    output = list(prompt)
    torch.manual_seed(args.seed)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if args.log_probs:
            scores = model(context[:, -model.config.block_size:], last_only=True)[0, -1].float()
            if model.adaptive_head is None:
                scores = scores.log_softmax(dim=-1)
            print(json.dumps(scores.tolist()))
            return
        for _ in range(args.max_new_tokens):
            logits = model(context[:, -model.config.block_size:], last_only=True)[:, -1].float()
            if args.temperature == 0:
                token = logits.argmax(dim=-1, keepdim=True)
            else:
                token = torch.multinomial((logits / args.temperature).softmax(-1), 1)
            value = token.item()
            if value == tokenizer.eos:
                break
            output.append(value)
            context = torch.cat((context, token), dim=1)
    print(tokenizer.decode(output))


if __name__ == "__main__":
    main()
