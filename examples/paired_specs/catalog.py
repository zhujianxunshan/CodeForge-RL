"""Deterministic original task pairs with examples that leave one rule undecided."""

import random

from codeforge.io import digest, validate_tasks

from . import crosscheck, solutions
from .problems import TOPICS, statement


def sample(topic, name, rng):
    if topic == "grid":
        n, m = rng.randint(3, 6), rng.randint(3, 6)
        p = rng.choice([0.2, 0.4, 0.6, 0.8])
        cells = tuple("".join("#" if rng.random() < p else "." for _ in range(m)) for _ in range(n))
        return (cells,), f"{n} {m}\n" + "\n".join(cells) + "\n"
    n = rng.randint(3, 12)
    if topic == "string":
        if name == "brackets":
            word = "".join(rng.choice("()") for _ in range(n))
        else:
            letters = "aaabc" if name == "doubles" else "abc"
            word = "".join(rng.choice(letters) for _ in range(n))
        return (word,), word + "\n"
    limit = rng.choice([3, 5, 10])
    values = tuple(rng.randrange(limit) for _ in range(n))
    line = " ".join(map(str, values)) + "\n"
    if topic == "parameter":
        k = rng.randint(1, 9)
        return (values, k), f"{n} {k}\n" + line
    return (values,), f"{n}\n" + line


def _inputs(topic, name):
    rng = random.Random("codeforge-v1/" + name)
    agree, disagree = [], []
    used = set()
    for _ in range(20000):
        entry, raw = sample(topic, name, rng)
        if raw in used:
            continue
        used.add(raw)
        outputs = getattr(solutions, topic)(name, *entry)
        same = outputs[0] == outputs[1]
        group = agree if same else disagree
        if len(group) == (10 if same else 8):
            continue
        if getattr(crosscheck, topic)(name, *entry) != outputs:
            raise ValueError(f"Answer checks disagree on {name}")
        group.append((raw, outputs))
        if len(agree) == 10 and len(disagree) == 8:
            break
    else:
        raise ValueError(f"Could not fill both conditions for {name}")
    hidden = agree[2:] + disagree
    rng.shuffle(hidden)
    return agree[:2], hidden


def generate():
    tasks = []
    for topic, names in TOPICS.items():
        for name in names:
            public, hidden = _inputs(topic, name)

            def select(entries, version):
                return [{"input": x, "output": str(y[version]) + "\n"} for x, y in entries]

            for v in range(2):
                examples = select(public, v)
                tasks.append(
                    dict(
                        id=f"spec/{topic}/{name}/{v}",
                        split="test",
                        problem=statement(topic, name, v, examples),
                        public=examples,
                        hidden=select(hidden, v),
                    )
                )
    return validate_tasks(sorted(tasks, key=lambda r: digest(r["id"])))
