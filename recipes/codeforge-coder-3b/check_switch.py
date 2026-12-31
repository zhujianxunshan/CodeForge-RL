"""Compare a shared-base retry adapter against separately loaded models on toy prompts."""

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from codeforge import coder
from codeforge.generation import load_generator
from codeforge.protocol import file_hash


def prompts():
    examples = [
        ("Read one integer n and print its square.", "print(0)", "Input 3. Expected 9, got 0."),
        ("Print the smaller of two input integers.", "print(1)", "Input 4 2. Expected 2, got 1."),
        (
            "Read one line and print it reversed.",
            "print(input())",
            "Input ab. Expected ba, got ab.",
        ),
    ]
    for problem, code, feedback in examples:
        yield (
            coder.message(dict(kind="first", problem=problem)),
            coder.message(dict(kind="repair", problem=problem, code=code, feedback=feedback)),
        )


def verify(model, solver, repairer, device="cuda"):
    import torch

    # Compare token streams before stripping fences or dropping a truncated program.
    def generate(adapter, second, steps):
        args = SimpleNamespace(
            model=model,
            adapter=adapter,
            retry_adapter=second,
            device=device,
            profile="coder-3b",
            temperature=0,
            max_new_tokens=64,
        )
        call = load_generator(args)
        with patch.object(coder, "decode", wraps=coder.decode) as decode:
            for text, retry in steps:
                call(text, 17, retry=retry)
            answers = [item.args[1] for item in decode.call_args_list]
        if len(answers) != len(steps) or not all(answers):
            raise ValueError("Expected an output token stream for every input")
        return answers

    def release():
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    cases = list(prompts())
    first = generate(solver, None, [(s, False) for s, _ in cases])
    release()
    fixed = generate(repairer, None, [(r, False) for _, r in cases])
    release()
    order = [(text, bool(i)) for pair in cases for i, text in enumerate(pair)]
    switched = generate(solver, repairer, order)
    if switched[::2] != first or switched[1::2] != fixed:
        raise ValueError("Adapter switching changed the generated tokens")
    return dict(
        device=device,
        first_adapter=file_hash(solver / "adapter_model.safetensors") if solver else None,
        retry_adapter=file_hash(repairer / "adapter_model.safetensors"),
        first_calls=len(first),
        retry_calls=len(fixed),
        tokens_compared=sum(map(len, switched)),
        identical=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--solver", type=Path, help="Omit to start from the bare base")
    parser.add_argument("--repairer", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    print(json.dumps(verify(args.model, args.solver, args.repairer, args.device), sort_keys=True))
