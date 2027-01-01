"""Reference algorithms for small inputs. These functions only construct answer keys."""

from collections import Counter, deque
from functools import lru_cache
from itertools import combinations, groupby
from operator import le, lt


def sequence(name, a):
    n = len(a)
    if name == "maximum":
        return a.index(max(a)) + 1, n - a[::-1].index(max(a))
    if name == "run":

        def longest(allowed):
            best = current = 1
            for x, y in zip(a, a[1:]):
                current = current + 1 if allowed(x, y) else 1
                best = max(best, current)
            return best

        return longest(lt), longest(le)
    if name == "inversions":
        strict = sum(x > y for x, y in combinations(a, 2))
        return strict, strict + sum(m * (m - 1) // 2 for m in Counter(a).values())
    if name == "runner":
        different = set(a) - {max(a)}
        return sorted(a)[-2], max(different, default=-1)
    if name == "climbs":
        rise = sum(max(0, y - x) for x, y in zip(a, a[1:]))
        return rise, rise + max(0, a[0] - a[-1])
    if name == "median":
        ordered = sorted(a)
        return ordered[(n - 1) // 2], ordered[n // 2]
    if name == "mode":
        counts = Counter(a)
        level = max(counts.values())
        choices = [x for x in counts if counts[x] == level]
        return min(choices), max(choices)
    if name == "picking":

        def best(values):
            prev = cur = 0
            for x in values:
                prev, cur = cur, max(cur, prev + x)
            return cur

        return best(a), max(best(a[1:]), best(a[:-1]))
    raise ValueError("Unknown sequence rule")


def parameter(name, a, k):
    n = len(a)
    if name == "cutoff":
        return sum(x < k for x in a), sum(x <= k for x in a)
    if name == "windows":

        def count(limit):
            left = s = total = 0
            for i, x in enumerate(a):
                s += x
                while s > limit:
                    s -= a[left]
                    left += 1
                total += i - left + 1
            return total

        return count(k - 1), count(k)
    if name == "difference":
        gaps = [abs(x - y) for x, y in combinations(a, 2)]
        return sum(x < k for x in gaps), sum(x <= k for x in gaps)
    if name == "jumps":

        def cost(distance):
            costs = [0]
            for x in a[1:]:
                costs.append(x + min(costs[-distance:]))
            return costs[-1]

        return cost(k), cost(k + 1)
    if name == "closest":
        dist = [abs(x - k) for x in a]
        return dist.index(min(dist)) + 1, n - dist[::-1].index(min(dist))
    if name == "echoes":
        gaps = [j - i for i, j in combinations(range(n), 2) if a[i] == a[j]]
        return sum(x < k for x in gaps), sum(x <= k for x in gaps)
    if name == "rotation":

        def rotate(d):
            d %= n
            return " ".join(map(str, a[d:] + a[:d]))

        return rotate(k), rotate(-k)
    if name == "variety":
        exact = enough = 0
        for i in range(n):
            found = set()
            for x in a[i:]:
                found.add(x)
                exact += len(found) == k
                enough += len(found) >= k
        return exact, enough
    raise ValueError("Unknown parameter rule")


def string(name, s):
    n = len(s)
    if name == "palindrome":

        @lru_cache(None)
        def best(i, j):
            if i >= j:
                return int(i == j)
            if s[i] == s[j]:
                return 2 + best(i + 1, j - 1)
            return max(best(i + 1, j), best(i, j - 1))

        part = 1
        for center in range(2 * n - 1):
            i, j = center // 2, (center + 1) // 2
            while i >= 0 and j < n and s[i] == s[j]:
                part = max(part, j - i + 1)
                i -= 1
                j += 1
        return part, best(0, n - 1)
    if name == "border":
        lengths = [i for i in range(1, n) if s.startswith(s[-i:])]
        return max(lengths, default=0), max((i for i in lengths if 2 * i <= n), default=0)
    if name == "doubles":
        return sum(s.startswith("aa", i) for i in range(n)), s.count("aa")
    if name == "brackets":
        stack = [-1]
        longest = count = 0
        for i, c in enumerate(s):
            if c == "(":
                stack.append(i)
            elif len(stack) > 1:
                count += 2
                stack.pop()
                longest = max(longest, i - stack[-1])
            else:
                stack[0] = i
        return longest, count
    if name == "triples":
        a = ab = abc = 0
        for ch in s:
            if ch == "a":
                a += 1
            if ch == "b":
                ab += a
            if ch == "c":
                abc += ab
        return s.count("abc"), abc
    if name == "deletion":

        def step(text):
            return "".join(c for c, group in groupby(text) if len(list(group)) == 1)

        first = step(s)
        text = first
        while True:
            new = step(text)
            if text == new:
                return len(first), len(new)
            text = new
    if name == "extension":

        def prefix(s):
            return next(n - i for i in range(n, 0, -1) if s[:i] == s[:i][::-1])

        return prefix(s), prefix(s[::-1])
    if name == "words":
        return n - 2, len({s[i : i + 3] for i in range(n - 2)})
    raise ValueError("Unknown string rule")


def grid(name, rows):
    n, m = len(rows), len(rows[0])
    board = {(i, j) for i in range(n) for j in range(m)}
    filled = {(i, j) for i, j in board if rows[i][j] == "#"}
    empty = board - filled

    def adjacent(i, j, diagonal=False):
        result = {(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)}
        if diagonal:
            result.update((i + di, j + dj) for di in (-1, 1) for dj in (-1, 1))
        return result

    if name == "islands":

        def components(diagonal):
            unvisited = filled.copy()
            total = 0
            while unvisited:
                total += 1
                frontier = [unvisited.pop()]
                while frontier:
                    others = unvisited & adjacent(*frontier.pop(), diagonal)
                    unvisited -= others
                    frontier.extend(others)
            return total

        return components(False), components(True)
    if name == "area":
        box = square = 0
        for start in range(n):
            valid = [True] * m
            for end in range(start, n):
                height = end - start + 1
                width = 0
                for col in range(m):
                    valid[col] &= (end, col) in filled
                    width = width + 1 if valid[col] else 0
                    box = max(box, width * height)
                    square = max(square, min(width, height) ** 2)
        return box, square
    if name == "neighbors":
        return tuple(
            sum(bool(adjacent(*cell, d) & filled) for cell in empty) for d in (False, True)
        )
    if name == "lights":
        occupied_rows = {i for i, j in filled}
        columns = {j for i, j in filled}
        return tuple(
            sum(rule((i in occupied_rows, j in columns)) for i, j in empty) for rule in (any, all)
        )
    if name == "lines":

        def count(rows):
            return sum(len(run) >= 2 for line in rows for run in "".join(line).split("."))

        return count(rows), count(zip(*rows))
    if name == "corners":
        boxes = squares = 0
        for top, bottom in combinations(range(n), 2):
            common = [j for j in range(m) if (top, j) in filled and (bottom, j) in filled]
            boxes += len(common) * (len(common) - 1) // 2
            squares += sum(j + bottom - top in common for j in common)
        return boxes, squares
    if name == "routes":

        @lru_cache(None)
        def paths(i, j, remaining):
            if i >= n or j >= m:
                return 0
            remaining -= int((i, j) in filled)
            if remaining < 0:
                return 0
            if (i, j) == (n - 1, m - 1):
                return int(remaining == 0)
            return paths(i + 1, j, remaining) + paths(i, j + 1, remaining)

        once = paths(0, 0, 1)
        return once, once + paths(0, 0, 0)
    if name == "fence":
        exposed = {p for p in empty if adjacent(*p) - board}
        queue = deque(exposed)
        while queue:
            fresh = (adjacent(*queue.popleft()) & empty) - exposed
            exposed.update(fresh)
            queue.extend(fresh)
        boundary = [cell for p in filled for cell in adjacent(*p) - filled]
        return len(boundary), sum(cell in exposed or cell not in board for cell in boundary)
    raise ValueError("Unknown grid rule")
