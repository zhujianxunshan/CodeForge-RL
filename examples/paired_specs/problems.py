"""All task statements are original. One requirement changes within each pair."""

# The format string is shared by both prompts. The placeholder is the only edit.
SEQUENCES = {
    "maximum": (
        "Print the 1-based position of the {} occurrence of the maximum value.",
        "first",
        "last",
    ),
    "run": (
        "Print the length of the longest contiguous block in which every entry after the first is {} its immediate predecessor.",
        "strictly greater than",
        "greater than or equal to",
    ),
    "inversions": ("Count index pairs i < j with a[i] {} a[j]. Print the count.", ">", ">="),
    "runner": (
        "Sort the numbers in descending order, {}. Print the second number in the resulting list, or -1 if there are fewer than two numbers.",
        "keeping every occurrence",
        "keeping one occurrence of each distinct value",
    ),
    "climbs": (
        "Visit the entries in order, starting at the first. {} Add up the positive increases between successive visits and print the sum.",
        "Stop at the last entry.",
        "After the last entry, visit the first once more.",
    ),
    "median": (
        "Print the middle value in sorted order. For even n, print the {} of the two middle values.",
        "smaller",
        "larger",
    ),
    "mode": (
        "Print a value occurring most often. If there is a tie, print the {} such value.",
        "smallest",
        "largest",
    ),
    "picking": (
        "Choose any set of entries with no two in neighboring positions. The first and last positions {} neighbors. Print the maximum possible sum of the chosen entries.",
        "are not",
        "are also",
    ),
}

PARAMETERS = {
    "cutoff": (
        "Print the number of positions whose value is {} k.",
        "strictly less than",
        "less than or equal to",
    ),
    "windows": (
        "Print the number of nonempty contiguous blocks with sum {} k. Count different position intervals separately.",
        "strictly less than",
        "less than or equal to",
    ),
    "difference": (
        "Print the number of index pairs i < j such that the absolute difference of their values is {} k.",
        "strictly less than",
        "at most",
    ),
    "jumps": (
        "Start on the first position for free. Each jump moves forward by an integer distance from 1 to {} inclusive and costs the value at the landing position. Print the minimum total cost to land on the last position.",
        "k",
        "k + 1",
    ),
    "closest": (
        "Find a position minimizing the absolute difference between its value and k. Print the {} such position, using 1-based indexing.",
        "leftmost",
        "rightmost",
    ),
    "echoes": (
        "Count pairs of positions i < j with equal values and j - i {} k. Print the count.",
        "<",
        "<=",
    ),
    "rotation": (
        "Rotate the sequence to the {} by k steps, wrapping at the ends. Print the resulting numbers in order, separated by spaces.",
        "left",
        "right",
    ),
    "variety": (
        "Print the count of nonempty contiguous blocks containing {} k distinct values. Two blocks with different endpoints count separately.",
        "exactly",
        "at least",
    ),
}

STRINGS = {
    "palindrome": (
        "From the given string, choose {} that reads the same in reverse. Print its maximum possible length.",
        "a contiguous substring",
        "a subsequence (you may delete any characters while preserving order)",
    ),
    "border": (
        "Find the longest proper prefix that is also a suffix. It must be shorter than the whole string. The prefix and suffix {} share positions. Print its length, or 0 if it does not exist.",
        "may",
        "must not",
    ),
    "doubles": (
        "Print the largest number of distinct starting positions of the substring aa that can be selected. The selected occurrences {} overlap.",
        "may",
        "must not",
    ),
    "brackets": (
        "Print the maximum length of a balanced parenthesis string that can be obtained by {}. The empty string is allowed. Balanced means every prefix has at least as many opening as closing parentheses and the two counts are equal at the end.",
        "taking a contiguous substring",
        "deleting arbitrary characters without reordering",
    ),
    "triples": (
        "Print the number of ways to select positions i < j < k carrying the characters a, b and c respectively. These three positions {} be consecutive.",
        "must",
        "need not",
    ),
    "deletion": (
        "In one round, delete all maximal runs of two or more identical consecutive letters, simultaneously. Join the remaining parts without spaces. Perform {}. Print the length of the remaining string.",
        "exactly one round",
        "rounds until no more deletions are possible",
    ),
    "extension": (
        "Make the string a palindrome by adding letters only {} the string. Print the minimum number of letters to add.",
        "before",
        "after",
    ),
    "words": (
        "Count the substrings of length three, counting {}. Print the count.",
        "each starting position separately",
        "each distinct string only once",
    ),
}

GRIDS = {
    "islands": (
        "Print the number of connected groups of filled cells. Two filled cells are adjacent when they share {}.",
        "an edge",
        "an edge or a corner",
    ),
    "area": (
        "Print the maximum area in cells of an axis-aligned {} of filled cells, or 0 if none exists.",
        "rectangle",
        "square",
    ),
    "neighbors": (
        "Print how many empty cells share {} with at least one filled cell.",
        "an edge",
        "an edge or a corner",
    ),
    "lights": (
        "For every empty cell consider these two conditions. Its row contains a filled cell. Its column contains a filled cell. Count the empty cells for which {}. Print the count.",
        "at least one condition holds",
        "both conditions hold",
    ),
    "lines": (
        "Print the number of maximal {} runs of at least two consecutive filled cells. Each run is counted once, regardless of its length.",
        "horizontal",
        "vertical",
    ),
    "corners": (
        "Consider every choice of two distinct rows and two distinct columns for which all four intersections are filled. {} Print the number of qualifying choices. The order of the chosen rows and the order of the chosen columns do not matter.",
        "All such choices qualify.",
        "A choice qualifies only if the row distance equals the column distance.",
    ),
    "routes": (
        "Count paths from the top left cell to the bottom right cell, moving one step right or down at a time. A path must visit {} one filled cell, including both endpoints in this count. Print the number of paths.",
        "exactly",
        "at most",
    ),
    "fence": (
        "Each filled cell is a unit square. Print the total length of its region's boundary, summed over all filled regions. Count every side next to the outside of the grid. Count sides next to {}. Empty cells connect through shared sides only.",
        "any empty cell",
        "an empty cell connected by empty cells to the grid border (including a border cell itself)",
    ),
}

TOPICS = {
    "sequence": SEQUENCES,
    "parameter": PARAMETERS,
    "string": STRINGS,
    "grid": GRIDS,
}


def statement(topic, name, version, examples):
    pattern, a, b = TOPICS[topic][name]
    body = pattern.format((a, b)[version])
    if topic in ("sequence", "parameter"):
        first = "n" if topic == "sequence" else "n and k, separated by a space"
        extra = "" if topic == "sequence" else " Also 1 <= k <= 9."
        fmt = f"The first line contains {first}. The second line contains n space-separated integers a[1], ..., a[n]. Here 3 <= n <= 12 and each value is from 0 to 9 inclusive.{extra}"
    elif topic == "string":
        chars = (
            "the parentheses ( and )" if name == "brackets" else "the lowercase letters a, b and c"
        )
        fmt = f"One line contains a string of length 3 through 12 made only of {chars}."
    else:
        fmt = "The first line contains two integers n and m (3 <= n, m <= 6). Each of the next n lines has m characters. A # is filled and a dot (.) is empty."
    parts = [
        body,
        "Input",
        fmt,
        "Read from standard input. Write only the requested answer to standard output.",
    ]
    for i, case in enumerate(examples, 1):
        parts.append(f"Example {i}\nInput\n{case['input']}Output\n{case['output']}".rstrip())
    return "\n\n".join(parts)
