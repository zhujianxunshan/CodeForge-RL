"""Create a synthetic CPU-only integration fixture without downloading weights.

This deliberately teaches a tiny Qwen2 model two answers to ONE exercise.
The model is only useful to test the software, never to measure coding ability.
"""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from codeforge.io import dump
from codeforge.prompts import prompt

TASK = {
    "id": "toy-double",
    "split": "train",
    "problem": "Read an integer n and print twice its value.",
    "public": [{"input": "2\n", "output": "4\n"}],
    "hidden": [{"input": "-3\n", "output": "-6\n"}],
}
PROGRAMS = ("print(int(input()) * 2)", "print(int(input()) * 3)")


def tokenizer():
    vocab = ["<pad>", "<eos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE({word: i for i, word in enumerate(vocab)}, []))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="<pad>",
        eos_token="<eos>",
        chat_template="{{messages[0]['content']}}\nAnswer\n",
    )


def warm_up(model, tok):
    # Teacher-force both alternatives with the same frequency and the same prefix.
    # Each differs by one digit. The optimizer only learns a small test fixture.
    requests = [
        {"kind": "first", "problem": TASK["problem"]},
        {
            "kind": "repair",
            "problem": TASK["problem"],
            "code": PROGRAMS[1],
            "feedback": 'wrong_answer\nInput: "2\\n"\nExpected: "4\\n"\nGot: "6\\n"',
        },
    ]
    batches = []
    for request in requests:
        prefix = tok.apply_chat_template(
            [{"role": "user", "content": prompt(request)}],
            tokenize=True,
            add_generation_prompt=True,
        )
        answers = [
            tok.encode("```python\n" + code + "\n```", add_special_tokens=False)
            + [tok.eos_token_id]
            for code in PROGRAMS
        ]
        ids = torch.tensor([prefix + answer for answer in answers], device="cpu")
        labels = ids.clone()
        labels[:, : len(prefix)] = -100
        batches.append((ids, labels))

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    model.train()
    for i in range(240):
        ids, labels = batches[i % len(batches)]
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        loss.backward()
        optimizer.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new directory")
    where = parser.parse_args().out
    where.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(123)
    torch.set_num_threads(1)
    tok = tokenizer()
    cfg = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.eos_token_id,
    )
    model = Qwen2ForCausalLM(cfg).to("cpu")
    warm_up(model, tok)
    model.save_pretrained(where / "model", safe_serialization=True)
    tok.save_pretrained(where / "model")
    dump(where / "tasks.jsonl", [TASK], lines=True)
    print(f"Created CPU integration fixture in {where}. It has memorized two programs.")


if __name__ == "__main__":
    main()
