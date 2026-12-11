"""Parse an item text file (exactly what a reader sees) back into numpy weights."""
import re

import numpy as np


def parse_digit_item(text):
    lines = text.splitlines()
    b2 = float(re.search(r"output bias:\s*(\S+)", text).group(1))
    W1, b1, W2 = [], [], []
    i = 0
    while i < len(lines):
        m = re.match(r"unit \d+: bias=(\S+) out=(\S+)", lines[i])
        if m:
            b1.append(float(m.group(1)))
            W2.append(float(m.group(2)))
            grid = [list(map(float, lines[i + 1 + r].split())) for r in range(8)]
            W1.append(np.array(grid).ravel())
            i += 9
        else:
            i += 1
    return {"W1": np.array(W1), "b1": np.array(b1), "W2": np.array(W2)[None, :], "b2": np.array([b2])}
