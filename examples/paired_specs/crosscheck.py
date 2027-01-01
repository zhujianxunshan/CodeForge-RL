"""A second implementation for each rule. Exhaustive enumeration is feasible at these sizes."""

from bisect import bisect_left, bisect_right
from itertools import combinations
from statistics import median_high, median_low


def sequence(name, a):
    n = len(a)
    if name in ("maximum", "mode"):
        keys = {p + 1: val if name == "maximum" else a.count(val) for p, val in enumerate(a)}
        picks = [
            i if name == "maximum" else a[i - 1] for i in keys if keys[i] == max(keys.values())
        ]
        return min(picks), max(picks)
    if name == "run":
        blocks = [a[i:j] for i in range(n) for j in range(i + 1, n + 1)]
        ordered = [x for x in blocks if list(x) == sorted(x)]
        return max(len(x) for x in ordered if len(set(x)) == len(x)), max(map(len, ordered))
    if name == "inversions":
        strict = weak = 0
        for j, val in enumerate(a):
            prev = sorted(a[:j])
            strict += j - bisect_right(prev, val)
            weak += j - bisect_left(prev, val)
        return strict, weak
    if name == "runner":
        x = list(a)
        x.remove(max(x))
        return max(x), max([i for i in a if i < max(a)] + [-1])
    if name == "climbs":
        total = sum(abs(a[i] - a[i - 1]) for i in range(1, n))
        return (total + a[-1] - a[0]) // 2, (total + abs(a[-1] - a[0])) // 2
    if name == "median":
        return median_low(a), median_high(a)
    if name == "picking":
        linear = ring = 0
        for mask in range(1 << n):
            if mask & (mask << 1):
                continue
            value = sum(a[i] for i in range(n) if mask >> i & 1)
            linear = max(linear, value)
            if not (mask & 1 and mask >> (n - 1)):
                ring = max(ring, value)
        return linear, ring
    raise ValueError(name)


def parameter(name, a, k):
    n = len(a)
    if name == "cutoff":
        b = sorted(a)
        return bisect_left(b, k), bisect_right(b, k)
    if name in ("windows", "variety"):
        totals = [
            sum(a[i:j]) if name == "windows" else len(set(a[i:j]))
            for i, j in combinations(range(n + 1), 2)
        ]
        if name == "windows":
            return sum(z < k for z in totals), sum(z <= k for z in totals)
        return totals.count(k), sum(z >= k for z in totals)
    if name == "difference":
        seq = sorted(a)
        return tuple(
            sum(bisect_left(seq, x + d) - i - 1 for i, x in enumerate(seq)) for d in (k, k + 1)
        )
    if name == "jumps":
        best = [sum(a), sum(a)]
        for mask in range(1 << (n - 2)):
            path = [0] + [j for j in range(1, n - 1) if mask >> (j - 1) & 1] + [n - 1]
            jump = max(right - left for left, right in zip(path, path[1:]))
            for i in range(2):
                if jump <= k + i:
                    best[i] = min(best[i], sum(a[p] for p in path[1:]))
        return tuple(best)
    if name == "closest":
        return tuple(min(range(n), key=lambda j: (abs(a[j] - k), sign * j)) + 1 for sign in (1, -1))
    if name == "echoes":
        return tuple(
            sum(a[i + 1 : i + 1 + width].count(x) for i, x in enumerate(a)) for width in (k - 1, k)
        )
    if name == "rotation":
        return tuple(" ".join(str(a[(i + t) % n]) for i in range(n)) for t in (k, -k))
    raise ValueError(name)


def string(name, s):
    n = len(s)
    if name in ("palindrome", "brackets"):

        def valid(word):
            if name == "palindrome":
                return word == word[::-1]
            while "()" in word:
                word = word.replace("()", "")
            return not word

        def largest(continuous):
            for length in range(n, 0, -1):
                if continuous:
                    parts = (s[i : i + length] for i in range(n - length + 1))
                else:
                    parts = map("".join, combinations(s, length))
                if any(map(valid, parts)):
                    return length
            return 0

        return largest(True), largest(False)
    if name == "border":
        suffix = {s[i:] for i in range(1, n)}
        possible = [len(word) for word in suffix if s.startswith(word)]
        return max([0] + possible), max([0] + [v for v in possible if v <= n - v])
    if name == "doubles":
        blocks = [len(x) for x in s.replace("c", "b").split("b") if x]
        return sum(z - 1 for z in blocks), sum(z // 2 for z in blocks)
    if name == "triples":
        t = [(i, k) for i, j, k in combinations(range(n), 3) if s[i] + s[j] + s[k] == "abc"]
        return sum(k == i + 2 for i, k in t), len(t)
    if name == "deletion":

        def remove(x):
            padded = "*" + x + "*"
            return "".join(
                b for a, b, c in zip(padded, padded[1:], padded[2:]) if a != b and b != c
            )

        once = remove(s)
        later = once
        for _ in range(n):
            later = remove(later)
        return len(once), len(later)
    if name == "extension":

        def before(word):
            for k in range(n + 1):
                new = word[n - k :][::-1] + word
                if new == new[::-1]:
                    return k
            raise ValueError("No extension")

        return before(s), before(s[::-1])
    if name == "words":
        counts = {}
        for a, b, c in zip(s, s[1:], s[2:]):
            counts[a, b, c] = counts.get((a, b, c), 0) + 1
        return sum(counts.values()), len(counts)
    raise ValueError(name)


def grid(name, rows):
    n, m = len(rows), len(rows[0])
    dark = [(i, j) for i in range(n) for j in range(m) if rows[i][j] == "#"]
    blank = [(i, j) for i in range(n) for j in range(m) if rows[i][j] == "."]

    def close(a, b, diag):
        di, dj = abs(a[0] - b[0]), abs(a[1] - b[1])
        return (max(di, dj) if diag else di + dj) == 1

    if name == "islands":

        def components(diag):
            ids = {cell: i for i, cell in enumerate(dark)}
            for a, b in combinations(dark, 2):
                if close(a, b, diag):
                    old, new = ids[a], ids[b]
                    ids = {cell: new if value == old else value for cell, value in ids.items()}
            return len(set(ids.values()))

        return components(False), components(True)
    if name == "area":
        areas = [0]
        squares = [0]
        for r, s in combinations(range(n + 1), 2):
            for c, d in combinations(range(m + 1), 2):
                if any(r <= i < s and c <= j < d for i, j in blank):
                    continue
                areas.append((s - r) * (d - c))
                if s - r == d - c:
                    squares.append(areas[-1])
        return max(areas), max(squares)
    if name == "neighbors":
        return tuple(
            sum(any(close(x, y, diag) for x in dark) for y in blank) for diag in (False, True)
        )
    if name == "lights":
        counts = [int("#" in rows[i]) + int(any(line[j] == "#" for line in rows)) for i, j in blank]
        return len(counts) - counts.count(0), counts.count(2)
    if name == "lines":
        return tuple(
            sum((i - di, j - dj) not in dark and (i + di, j + dj) in dark for i, j in dark)
            for di, dj in ((0, 1), (1, 0))
        )
    if name == "corners":
        all_boxes = squares = 0
        for (i, j), (k, col) in combinations(dark, 2):
            if i < k and j < col and (i, col) in dark and (k, j) in dark:
                all_boxes += 1
                squares += k - i == col - j
        return all_boxes, squares
    if name == "routes":
        counts = []
        for down in combinations(range(n + m - 2), n - 1):
            total = int((0, 0) in dark)
            i = j = 0
            for step in range(n + m - 2):
                if step in down:
                    i += 1
                else:
                    j += 1
                total += (i, j) in dark
            counts.append(total)
        return counts.count(1), counts.count(0) + counts.count(1)
    if name == "fence":
        total = 4 * len(dark) - 2 * sum(close(a, b, False) for a, b in combinations(dark, 2))
        lakes = {(i, j) for i, j in blank if 0 < i < n - 1 and 0 < j < m - 1}
        while True:
            rim = {p for p in lakes if any(close(p, b, False) and b not in lakes for b in blank)}
            if not rim:
                break
            lakes -= rim
        return total, total - sum(close(x, y, False) for x in lakes for y in dark)
    raise ValueError(name)
