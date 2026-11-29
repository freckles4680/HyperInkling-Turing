"""Tasks of evals/agentic_bench.py: original, self-contained (no download), each with a
reference so `agentic_bench.py selfcheck` can prove the checks themselves are right."""

import random

import agentic_tasks_hard as H

# --- code: write one function; hidden asserts run it ------------------------------------
# (name, statement, reference solution, asserts)
CODE = [
    ("merge_intervals", "merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]: merge overlapping or touching closed intervals; return them sorted by start.",
     "def merge_intervals(intervals):\n    out = []\n    for a, b in sorted(intervals):\n        if out and a <= out[-1][1]:\n            out[-1] = (out[-1][0], max(out[-1][1], b))\n        else:\n            out.append((a, b))\n    return out\n",
     "assert merge_intervals([]) == []\nassert merge_intervals([(1, 3), (2, 6), (8, 10)]) == [(1, 6), (8, 10)]\nassert merge_intervals([(5, 7), (1, 2), (2, 4)]) == [(1, 4), (5, 7)]\nassert merge_intervals([(1, 10), (2, 3)]) == [(1, 10)]"),
    ("roman_to_int", "roman_to_int(s: str) -> int: value of a valid Roman numeral (I, V, X, L, C, D, M with subtractive pairs).",
     "def roman_to_int(s):\n    v = dict(I=1, V=5, X=10, L=50, C=100, D=500, M=1000)\n    t = 0\n    for i, c in enumerate(s):\n        t += -v[c] if i + 1 < len(s) and v[c] < v[s[i + 1]] else v[c]\n    return t\n",
     "assert roman_to_int('III') == 3\nassert roman_to_int('MCMXCIV') == 1994\nassert roman_to_int('XLII') == 42\nassert roman_to_int('CDXLIV') == 444"),
    ("int_to_base", "int_to_base(n: int, base: int) -> str: n written in the given base (2 to 36) with digits 0-9 then lowercase a-z; a leading '-' for negatives; '0' for zero.",
     "def int_to_base(n, base):\n    d = '0123456789abcdefghijklmnopqrstuvwxyz'\n    if n == 0:\n        return '0'\n    s, m = '', abs(n)\n    while m:\n        s = d[m % base] + s\n        m //= base\n    return ('-' if n < 0 else '') + s\n",
     "assert int_to_base(0, 2) == '0'\nassert int_to_base(255, 16) == 'ff'\nassert int_to_base(-10, 2) == '-1010'\nassert int_to_base(35, 36) == 'z'\nassert int_to_base(1295, 36) == 'zz'"),
    ("balanced", "balanced(s: str) -> bool: True when every (, [, { in s is closed by the matching bracket in the right order; other characters are ignored.",
     "def balanced(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    st = []\n    for c in s:\n        if c in '([{':\n            st.append(c)\n        elif c in pairs:\n            if not st or st.pop() != pairs[c]:\n                return False\n    return not st\n",
     "assert balanced('') is True\nassert balanced('a(b[c]{d})') is True\nassert balanced('(]') is False\nassert balanced('((') is False\nassert balanced('}') is False"),
    ("rle_encode", "rle_encode(s: str) -> str: run-length encoding where each run becomes the character followed by its count, the count omitted when it is 1 ('aaabcc' -> 'a3bc2').",
     "def rle_encode(s):\n    out, i = [], 0\n    while i < len(s):\n        j = i\n        while j < len(s) and s[j] == s[i]:\n            j += 1\n        out.append(s[i] + (str(j - i) if j - i > 1 else ''))\n        i = j\n    return ''.join(out)\n",
     "assert rle_encode('') == ''\nassert rle_encode('aaabcc') == 'a3bc2'\nassert rle_encode('abc') == 'abc'\nassert rle_encode('zzzzzzzzzzzz') == 'z12'"),
    ("spiral", "spiral(matrix: list[list[int]]) -> list[int]: the elements of a rectangular matrix in clockwise spiral order starting at the top-left.",
     "def spiral(matrix):\n    out = []\n    m = [list(r) for r in matrix]\n    while m:\n        out += m.pop(0)\n        m = [list(r) for r in zip(*m)][::-1]\n    return out\n",
     "assert spiral([]) == []\nassert spiral([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]\nassert spiral([[1, 2], [3, 4], [5, 6]]) == [1, 2, 4, 6, 5, 3]\nassert spiral([[7]]) == [7]"),
    ("topo_sort", "topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int] | None: a topological order of nodes 0..n-1 where an edge (a, b) means a comes before b; among valid orders return the lexicographically smallest; None when there is a cycle.",
     "import heapq\ndef topo_sort(n, edges):\n    adj = [[] for _ in range(n)]\n    deg = [0] * n\n    for a, b in edges:\n        adj[a].append(b)\n        deg[b] += 1\n    h = [i for i in range(n) if not deg[i]]\n    heapq.heapify(h)\n    out = []\n    while h:\n        a = heapq.heappop(h)\n        out.append(a)\n        for b in adj[a]:\n            deg[b] -= 1\n            if not deg[b]:\n                heapq.heappush(h, b)\n    return out if len(out) == n else None\n",
     "assert topo_sort(3, []) == [0, 1, 2]\nassert topo_sort(4, [(3, 0), (1, 0), (2, 1)]) == [2, 1, 3, 0]\nassert topo_sort(2, [(0, 1), (1, 0)]) is None\nassert topo_sort(4, [(0, 3), (0, 2), (2, 1)]) == [0, 2, 1, 3]"),
    ("shortest_path", "shortest_path(graph: dict[str, dict[str, int]], src: str, dst: str) -> int | None: length of the cheapest path in a directed graph with non-negative weights (graph[a][b] is the weight of a->b); None when dst is unreachable; 0 when src == dst.",
     "import heapq\ndef shortest_path(graph, src, dst):\n    dist = {src: 0}\n    h = [(0, src)]\n    while h:\n        d, a = heapq.heappop(h)\n        if a == dst:\n            return d\n        if d > dist.get(a, 1e18):\n            continue\n        for b, w in graph.get(a, {}).items():\n            if d + w < dist.get(b, 1e18):\n                dist[b] = d + w\n                heapq.heappush(h, (d + w, b))\n    return None\n",
     "g = {'a': {'b': 7, 'c': 2}, 'c': {'b': 3, 'd': 8}, 'b': {'d': 1}}\nassert shortest_path(g, 'a', 'd') == 6\nassert shortest_path(g, 'a', 'a') == 0\nassert shortest_path(g, 'd', 'a') is None\nassert shortest_path(g, 'c', 'b') == 3"),
    ("flatten_json", "flatten_json(obj) -> dict: flatten nested dicts and lists into one dict whose keys are paths joined with '.', list positions as their index ('a.0.b'); scalars at the top level map to the key ''; empty dicts and lists are dropped.",
     "def flatten_json(obj):\n    out = {}\n    def go(o, p):\n        if isinstance(o, dict):\n            for k, v in o.items():\n                go(v, p + [str(k)])\n        elif isinstance(o, list):\n            for i, v in enumerate(o):\n                go(v, p + [str(i)])\n        else:\n            out['.'.join(p)] = o\n    go(obj, [])\n    return out\n",
     "assert flatten_json({'a': 1, 'b': {'c': [10, {'d': None}]}}) == {'a': 1, 'b.c.0': 10, 'b.c.1.d': None}\nassert flatten_json(5) == {'': 5}\nassert flatten_json({'x': {}, 'y': []}) == {}"),
    ("lru", "class LRU with __init__(self, capacity: int), get(self, key) -> value or None (counts as a use), put(self, key, value) (insert or update, counts as a use; when over capacity evict the least recently used key).",
     "from collections import OrderedDict\nclass LRU:\n    def __init__(self, capacity):\n        self.c, self.d = capacity, OrderedDict()\n    def get(self, key):\n        if key not in self.d:\n            return None\n        self.d.move_to_end(key)\n        return self.d[key]\n    def put(self, key, value):\n        self.d[key] = value\n        self.d.move_to_end(key)\n        if len(self.d) > self.c:\n            self.d.popitem(last=False)\n",
     "c = LRU(2)\nc.put('a', 1); c.put('b', 2)\nassert c.get('a') == 1\nc.put('c', 3)\nassert c.get('b') is None\nassert c.get('c') == 3\nc.put('a', 10); c.put('d', 4)\nassert c.get('c') is None\nassert c.get('a') == 10 and c.get('d') == 4"),
    ("word_wrap", "word_wrap(text: str, width: int) -> list[str]: greedy wrap of the whitespace-separated words into lines of at most width characters, words joined by one space; a word longer than width gets a line of its own, unbroken; no empty lines.",
     "def word_wrap(text, width):\n    lines, cur = [], ''\n    for w in text.split():\n        if cur and len(cur) + 1 + len(w) > width:\n            lines.append(cur)\n            cur = w\n        else:\n            cur = w if not cur else cur + ' ' + w\n    if cur:\n        lines.append(cur)\n    return lines\n",
     "assert word_wrap('', 5) == []\nassert word_wrap('the quick brown fox', 10) == ['the quick', 'brown fox']\nassert word_wrap('a  bb   ccc', 4) == ['a bb', 'ccc']\nassert word_wrap('tiny enormousword x', 6) == ['tiny', 'enormousword', 'x']"),
    ("parse_duration", "parse_duration(s: str) -> int: total seconds of a duration such as '1h30m', '45s', '2d4h', '1w' made of integer+unit parts (w, d, h, m, s) in any order, optional spaces between parts; raise ValueError for an empty or malformed string.",
     "import re\ndef parse_duration(s):\n    u = dict(w=604800, d=86400, h=3600, m=60, s=1)\n    t = s.replace(' ', '')\n    if not t or not re.fullmatch(r'(\\d+[wdhms])+', t):\n        raise ValueError(s)\n    return sum(int(n) * u[k] for n, k in re.findall(r'(\\d+)([wdhms])', t))\n",
     "assert parse_duration('45s') == 45\nassert parse_duration('1h30m') == 5400\nassert parse_duration('2d 4h') == 187200\nassert parse_duration('1w') == 604800\nfor bad in ('', '10', 'h', '5x', '1h-2m'):\n    try:\n        parse_duration(bad)\n        raise AssertionError(bad)\n    except ValueError:\n        pass"),
    ("lcs", "lcs(a: str, b: str) -> int: length of the longest common subsequence.",
     "def lcs(a, b):\n    p = [0] * (len(b) + 1)\n    for x in a:\n        c = [0]\n        for j, y in enumerate(b):\n            c.append(p[j] + 1 if x == y else max(p[j + 1], c[j]))\n        p = c\n    return p[-1]\n",
     "assert lcs('', 'abc') == 0\nassert lcs('abcde', 'ace') == 3\nassert lcs('AGGTAB', 'GXTXAYB') == 4\nassert lcs('abc', 'def') == 0"),
    ("eval_rpn", "eval_rpn(tokens: list[str]) -> float: evaluate reverse Polish notation with + - * / on numbers (true division); raise ValueError on a malformed expression (too few operands or leftovers).",
     "def eval_rpn(tokens):\n    st = []\n    for t in tokens:\n        if t in '+-*/' and len(t) == 1:\n            if len(st) < 2:\n                raise ValueError\n            b, a = st.pop(), st.pop()\n            st.append(a + b if t == '+' else a - b if t == '-' else a * b if t == '*' else a / b)\n        else:\n            st.append(float(t))\n    if len(st) != 1:\n        raise ValueError\n    return st[0]\n",
     "assert eval_rpn(['3', '4', '+', '2', '*']) == 14\nassert abs(eval_rpn(['5', '1', '2', '+', '4', '*', '+', '3', '-']) - 14) < 1e-9\nassert eval_rpn(['7', '2', '/']) == 3.5\nassert eval_rpn(['-3', '2', '*']) == -6\nfor bad in (['1', '+'], ['1', '2'], []):\n    try:\n        eval_rpn(bad)\n        raise AssertionError(bad)\n    except ValueError:\n        pass"),
    ("group_anagrams", "group_anagrams(words: list[str]) -> list[list[str]]: group words that are anagrams of each other (case-sensitive); each group sorted alphabetically, the groups sorted by their first word.",
     "def group_anagrams(words):\n    g = {}\n    for w in words:\n        g.setdefault(''.join(sorted(w)), []).append(w)\n    return sorted(sorted(v) for v in g.values())\n",
     "assert group_anagrams([]) == []\nassert group_anagrams(['eat', 'tea', 'tan', 'ate', 'nat', 'bat']) == [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]\nassert group_anagrams(['a', 'A']) == [['A'], ['a']]"),
    ("next_permutation", "next_permutation(a: list[int]) -> list[int]: the next lexicographic permutation as a new list; the smallest (sorted) one when a is the last permutation.",
     "def next_permutation(a):\n    a = list(a)\n    i = len(a) - 2\n    while i >= 0 and a[i] >= a[i + 1]:\n        i -= 1\n    if i < 0:\n        return sorted(a)\n    j = len(a) - 1\n    while a[j] <= a[i]:\n        j -= 1\n    a[i], a[j] = a[j], a[i]\n    a[i + 1:] = reversed(a[i + 1:])\n    return a\n",
     "assert next_permutation([1, 2, 3]) == [1, 3, 2]\nassert next_permutation([3, 2, 1]) == [1, 2, 3]\nassert next_permutation([1, 1, 5]) == [1, 5, 1]\nassert next_permutation([2, 3, 1]) == [3, 1, 2]\nassert next_permutation([]) == []"),
    ("csv_parse", "csv_parse(line: str) -> list[str]: split one CSV line on commas; a field may be wrapped in double quotes, inside which commas are literal and a doubled quote \"\" is one quote; unquoted fields are kept as they are (no trimming).",
     "def csv_parse(line):\n    out, cur, q, i = [], '', False, 0\n    while i < len(line):\n        c = line[i]\n        if q:\n            if c == '\"' and line[i + 1:i + 2] == '\"':\n                cur += '\"'\n                i += 1\n            elif c == '\"':\n                q = False\n            else:\n                cur += c\n        elif c == '\"':\n            q = True\n        elif c == ',':\n            out.append(cur)\n            cur = ''\n        else:\n            cur += c\n        i += 1\n    out.append(cur)\n    return out\n",
     "assert csv_parse('a,b,c') == ['a', 'b', 'c']\nassert csv_parse('a,\"b,c\",d') == ['a', 'b,c', 'd']\nassert csv_parse('\"say \"\"hi\"\"\",x') == ['say \"hi\"', 'x']\nassert csv_parse('') == ['']\nassert csv_parse('a,,') == ['a', '', '']\nassert csv_parse(' a , b') == [' a ', ' b']"),
    ("bin_search_first", "bin_search_first(a: list[int], x: int) -> int: index of the first occurrence of x in the sorted list a, or -1; must run in O(log n).",
     "import bisect\ndef bin_search_first(a, x):\n    i = bisect.bisect_left(a, x)\n    return i if i < len(a) and a[i] == x else -1\n",
     "assert bin_search_first([], 1) == -1\nassert bin_search_first([1, 2, 2, 2, 3], 2) == 1\nassert bin_search_first([1, 3, 5], 4) == -1\nassert bin_search_first([5, 5, 5], 5) == 0\nassert bin_search_first(list(range(0, 10 ** 6, 2)), 777776) == 388888"),
    ("matrix_rotate", "matrix_rotate(m: list[list[int]], turns: int) -> list[list[int]]: the rectangular matrix rotated clockwise by 90 degrees `turns` times (turns may be negative or larger than 3) as a new matrix.",
     "def matrix_rotate(m, turns):\n    m = [list(r) for r in m]\n    for _ in range(turns % 4):\n        m = [list(r) for r in zip(*m[::-1])]\n    return m\n",
     "assert matrix_rotate([[1, 2], [3, 4]], 1) == [[3, 1], [4, 2]]\nassert matrix_rotate([[1, 2, 3]], 1) == [[1], [2], [3]]\nassert matrix_rotate([[1, 2], [3, 4]], -1) == [[2, 4], [1, 3]]\nassert matrix_rotate([[1, 2], [3, 4]], 8) == [[1, 2], [3, 4]]"),
    ("semver_sort", "semver_sort(versions: list[str]) -> list[str]: sort 'MAJOR.MINOR.PATCH' versions ascending by numeric value; a version with a pre-release suffix after '-' (e.g. '1.2.0-rc1') sorts before the same version without one, and pre-releases of one version sort by suffix as text.",
     "def semver_sort(versions):\n    def key(v):\n        core, _, pre = v.partition('-')\n        return (tuple(int(x) for x in core.split('.')), pre == '', pre)\n    return sorted(versions, key=key)\n",
     "assert semver_sort(['1.10.0', '1.2.0', '1.2.10', '1.2.9']) == ['1.2.0', '1.2.9', '1.2.10', '1.10.0']\nassert semver_sort(['2.0.0', '2.0.0-rc1', '2.0.0-beta', '1.9.9']) == ['1.9.9', '2.0.0-beta', '2.0.0-rc1', '2.0.0']"),
    ("knapsack", "knapsack(items: list[tuple[int, int]], capacity: int) -> int: the best total value of a subset of (weight, value) items whose total weight is at most capacity (each item used at most once).",
     "def knapsack(items, capacity):\n    best = [0] * (capacity + 1)\n    for w, v in items:\n        for c in range(capacity, w - 1, -1):\n            best[c] = max(best[c], best[c - w] + v)\n    return best[capacity]\n",
     "assert knapsack([], 10) == 0\nassert knapsack([(1, 1), (3, 4), (4, 5), (5, 7)], 7) == 9\nassert knapsack([(5, 10)], 4) == 0\nassert knapsack([(2, 3), (2, 3), (3, 5)], 4) == 6"),
    ("rate_limiter", "class RateLimiter with __init__(self, limit: int, window: float) and allow(self, now: float) -> bool: sliding window; a call at time `now` is allowed when fewer than `limit` allowed calls happened in the half-open interval (now - window, now]; only allowed calls count; `now` never decreases.",
     "from collections import deque\nclass RateLimiter:\n    def __init__(self, limit, window):\n        self.l, self.w, self.q = limit, window, deque()\n    def allow(self, now):\n        while self.q and self.q[0] <= now - self.w:\n            self.q.popleft()\n        if len(self.q) < self.l:\n            self.q.append(now)\n            return True\n        return False\n",
     "r = RateLimiter(2, 10.0)\nassert r.allow(0.0) and r.allow(1.0)\nassert not r.allow(5.0)\nassert r.allow(10.0)\nassert not r.allow(10.5)\nassert r.allow(11.0)"),
    ("diff_dicts", "diff_dicts(old: dict, new: dict) -> dict: {'added': keys only in new, 'removed': keys only in old, 'changed': keys in both with different values}, each a sorted list.",
     "def diff_dicts(old, new):\n    return {'added': sorted(set(new) - set(old)), 'removed': sorted(set(old) - set(new)),\n            'changed': sorted(k for k in set(old) & set(new) if old[k] != new[k])}\n",
     "assert diff_dicts({}, {}) == {'added': [], 'removed': [], 'changed': []}\nassert diff_dicts({'a': 1, 'b': 2, 'c': 3}, {'b': 2, 'c': 4, 'd': 5}) == {'added': ['d'], 'removed': ['a'], 'changed': ['c']}"),
    ("tokenize_expr", "tokenize_expr(s: str) -> list[str]: split an arithmetic expression into tokens: numbers (digits with an optional single decimal point), identifiers (letters, digits, underscore, not starting with a digit), the operators + - * / ** ( ) , as separate tokens ('**' is one token); whitespace is skipped; raise ValueError on any other character.",
     "import re\ndef tokenize_expr(s):\n    out, i = [], 0\n    pat = re.compile(r'\\s*(\\d+\\.\\d*|\\.\\d+|\\d+|[A-Za-z_]\\w*|\\*\\*|[-+*/(),])')\n    s = s.rstrip()\n    while i < len(s):\n        m = pat.match(s, i)\n        if not m:\n            raise ValueError(s[i:])\n        out.append(m.group(1))\n        i = m.end()\n    return out\n",
     "assert tokenize_expr('') == []\nassert tokenize_expr('3.5*(x_1 + 2)**2') == ['3.5', '*', '(', 'x_1', '+', '2', ')', '**', '2']\nassert tokenize_expr(' max(a,b) / 10 ') == ['max', '(', 'a', ',', 'b', ')', '/', '10']\ntry:\n    tokenize_expr('2 $ 3')\n    raise AssertionError\nexcept ValueError:\n    pass"),
]

CODE += H.CODE

# --- fix: a small repository with a failing test; tools read, write and run the tests ----
# (name, {file: buggy content}, test file content, {file: fixed content})
_T = "import sys\nsys.path.insert(0, '.')\n"
FIX = [
    ("pagination", {"pager.py": "def page(items, number, size):\n    \"\"\"Page `number` (1-based) of `items`, `size` items a page.\"\"\"\n    start = number * size\n    return items[start:start + size]\n\n\ndef pages(items, size):\n    return len(items) // size\n"},
     _T + "from pager import page, pages\nassert page(list(range(10)), 1, 3) == [0, 1, 2]\nassert page(list(range(10)), 4, 3) == [9]\nassert pages(list(range(10)), 3) == 4\nassert pages(list(range(9)), 3) == 3\nassert pages([], 3) == 0\nprint('ok')\n",
     {"pager.py": "def page(items, number, size):\n    start = (number - 1) * size\n    return items[start:start + size]\n\n\ndef pages(items, size):\n    return (len(items) + size - 1) // size\n"}),
    ("mutable_default", {"cart.py": "class Cart:\n    def __init__(self, items=[]):\n        self.items = items\n\n    def add(self, name, price, qty=1):\n        self.items.append((name, price, qty))\n\n    def total(self):\n        return sum(price for _, price, qty in self.items)\n"},
     _T + "from cart import Cart\na = Cart()\na.add('pen', 2.0, 3)\nb = Cart()\nassert b.items == []\nb.add('ink', 5.0)\nassert a.total() == 6.0\nassert b.total() == 5.0\nprint('ok')\n",
     {"cart.py": "class Cart:\n    def __init__(self, items=None):\n        self.items = list(items or [])\n\n    def add(self, name, price, qty=1):\n        self.items.append((name, price, qty))\n\n    def total(self):\n        return sum(price * qty for _, price, qty in self.items)\n"}),
    ("config_merge", {"config.py": "def merge(base, override):\n    \"\"\"Recursively merge override into a copy of base; override wins on conflicts.\"\"\"\n    out = base\n    for key, value in override.items():\n        if isinstance(value, dict) and key in out:\n            out[key] = merge(out[key], value)\n        else:\n            out[key] = value\n    return out\n", "defaults.py": "DEFAULTS = {'db': {'host': 'localhost', 'port': 5432}, 'debug': False}\n"},
     _T + "from config import merge\nfrom defaults import DEFAULTS\nc = merge(DEFAULTS, {'db': {'port': 6000}, 'debug': True})\nassert c == {'db': {'host': 'localhost', 'port': 6000}, 'debug': True}\nassert DEFAULTS == {'db': {'host': 'localhost', 'port': 5432}, 'debug': False}\nassert merge({'a': 1}, {'a': {'b': 2}}) == {'a': {'b': 2}}\nprint('ok')\n",
     {"config.py": "def merge(base, override):\n    out = dict(base)\n    for key, value in override.items():\n        if isinstance(value, dict) and isinstance(out.get(key), dict):\n            out[key] = merge(out[key], value)\n        else:\n            out[key] = value\n    return out\n"}),
    ("stats", {"stats.py": "def median(values):\n    s = sorted(values)\n    return s[len(s) // 2]\n\n\ndef mode(values):\n    \"\"\"Most common value; the smallest one on ties.\"\"\"\n    counts = {}\n    for v in values:\n        counts[v] = counts.get(v, 0) + 1\n    return max(counts, key=counts.get)\n"},
     _T + "from stats import median, mode\nassert median([3, 1, 2]) == 2\nassert median([4, 1, 3, 2]) == 2.5\nassert mode([3, 1, 3, 1, 2]) == 1\nassert mode([5]) == 5\nprint('ok')\n",
     {"stats.py": "def median(values):\n    s = sorted(values)\n    n = len(s)\n    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2\n\n\ndef mode(values):\n    counts = {}\n    for v in values:\n        counts[v] = counts.get(v, 0) + 1\n    return min(counts, key=lambda v: (-counts[v], v))\n"}),
    ("slugify", {"text.py": "import re\n\n\ndef slugify(title):\n    \"\"\"Lowercase, runs of non-alphanumerics become one '-', none at the ends.\"\"\"\n    return re.sub(r'[^a-z0-9]', '-', title.lower())\n", "util.py": "from text import slugify\n\n\ndef filename(title, ext):\n    return slugify(title) + ext\n"},
     _T + "from text import slugify\nfrom util import filename\nassert slugify('Hello, World!') == 'hello-world'\nassert slugify('  a  b  ') == 'a-b'\nassert slugify('C++ & Rust') == 'c-rust'\nassert filename('My Notes', 'md') == 'my-notes.md'\nprint('ok')\n",
     {"text.py": "import re\n\n\ndef slugify(title):\n    return re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')\n", "util.py": "from text import slugify\n\n\ndef filename(title, ext):\n    return slugify(title) + '.' + ext\n"}),
    ("inventory", {"inventory.py": "class Inventory:\n    def __init__(self):\n        self.stock = {}\n\n    def add(self, sku, qty):\n        self.stock[sku] = qty\n\n    def remove(self, sku, qty):\n        if self.stock.get(sku, 0) < qty:\n            raise ValueError('insufficient stock')\n        self.stock[sku] -= qty\n\n    def low(self, threshold):\n        return [s for s, q in self.stock.items() if q < threshold]\n"},
     _T + "from inventory import Inventory\ni = Inventory()\ni.add('a', 5)\ni.add('a', 3)\nassert i.stock['a'] == 8\ni.remove('a', 8)\nassert 'a' not in i.stock\ni.add('b', 2); i.add('c', 9); i.add('d', 1)\nassert i.low(2) == ['b', 'd']\ntry:\n    i.remove('zz', 1)\n    raise AssertionError\nexcept ValueError:\n    pass\nprint('ok')\n",
     {"inventory.py": "class Inventory:\n    def __init__(self):\n        self.stock = {}\n\n    def add(self, sku, qty):\n        self.stock[sku] = self.stock.get(sku, 0) + qty\n\n    def remove(self, sku, qty):\n        if self.stock.get(sku, 0) < qty:\n            raise ValueError('insufficient stock')\n        self.stock[sku] -= qty\n        if not self.stock[sku]:\n            del self.stock[sku]\n\n    def low(self, threshold):\n        return sorted(s for s, q in self.stock.items() if q <= threshold)\n"}),
    ("timeparse", {"clock.py": "def to_minutes(hhmm):\n    \"\"\"'HH:MM' (24 h) -> minutes since midnight.\"\"\"\n    h, m = hhmm.split(':')\n    return int(h) * 60 + int(m)\n\n\ndef span(start, end):\n    \"\"\"Minutes from start to end; an end before the start is on the next day.\"\"\"\n    return to_minutes(end) - to_minutes(start)\n\n\ndef fmt(minutes):\n    return f'{minutes // 60}:{minutes % 60}'\n"},
     _T + "from clock import to_minutes, span, fmt\nassert to_minutes('07:05') == 425\nassert span('09:00', '17:30') == 510\nassert span('22:00', '06:00') == 480\nassert fmt(425) == '07:05'\nassert fmt(0) == '00:00'\nprint('ok')\n",
     {"clock.py": "def to_minutes(hhmm):\n    h, m = hhmm.split(':')\n    return int(h) * 60 + int(m)\n\n\ndef span(start, end):\n    return (to_minutes(end) - to_minutes(start)) % 1440\n\n\ndef fmt(minutes):\n    return f'{minutes // 60:02d}:{minutes % 60:02d}'\n"}),
    ("dedupe", {"records.py": "def dedupe(records, key):\n    \"\"\"Keep the last record for each value of `key`, in the order of first appearance.\"\"\"\n    seen = {}\n    for r in records:\n        if r[key] not in seen:\n            seen[r[key]] = r\n    return list(seen.values())\n\n\ndef index_by(records, key):\n    return {r[key]: r for r in dedupe(records, key)}\n"},
     _T + "from records import dedupe, index_by\nrs = [{'id': 1, 'v': 'a'}, {'id': 2, 'v': 'b'}, {'id': 1, 'v': 'c'}]\nassert dedupe(rs, 'id') == [{'id': 1, 'v': 'c'}, {'id': 2, 'v': 'b'}]\nassert index_by(rs, 'id')[1]['v'] == 'c'\nassert dedupe([], 'id') == []\nprint('ok')\n",
     {"records.py": "def dedupe(records, key):\n    seen = {}\n    for r in records:\n        seen[r[key]] = r\n    return list(seen.values())\n\n\ndef index_by(records, key):\n    return {r[key]: r for r in dedupe(records, key)}\n"}),
]

FIX += H.FIX

# --- chain: questions over a small database reached only through tools -------------------


def database():
    rng = random.Random(7)
    first = ["Ada", "Boris", "Chen", "Dalia", "Emil", "Fatima", "Goran", "Hana", "Ivo", "Jun"]
    last = ["Marsh", "Okafor", "Lindqvist", "Varga", "Tanaka", "Moreau", "Kowal", "Silva"]
    cats = ["tools", "garden", "kitchen", "office"]
    names = ["hammer", "trowel", "whisk", "stapler", "wrench", "rake", "ladle", "binder",
             "chisel", "hose", "grater", "marker"]
    products = {f"P{100 + i}": {"sku": f"P{100 + i}", "name": n, "category": cats[i % 4],
                                "price": round(rng.uniform(3, 60), 2)} for i, n in enumerate(names)}
    customers, orders = {}, {}
    for i in range(10):
        cid = f"C{i + 1:02d}"
        name = f"{first[i]} {last[rng.randrange(len(last))]}"
        customers[cid] = {"id": cid, "name": name, "email": f"{first[i].lower()}@example.org"}
    oid = 5000
    for cid in customers:
        for _ in range(rng.randint(2, 3)):
            oid += rng.randint(1, 9)
            skus = rng.sample(sorted(products), rng.randint(1, 3))
            orders[f"O{oid}"] = {"id": f"O{oid}", "customer_id": cid,
                                 "items": [{"sku": s, "qty": rng.randint(1, 5)} for s in skus]}
    return customers, orders, products


def chain_tasks():
    customers, orders, products = database()
    by_customer = {c: [o for o in orders.values() if o["customer_id"] == c] for c in customers}
    total = lambda o: round(sum(i["qty"] * products[i["sku"]]["price"] for i in o["items"]), 2)  # noqa: E731
    tasks = []
    for cid in ("C02", "C05", "C08"):
        name, mine = customers[cid]["name"], by_customer[cid]
        tasks.append((f"spent-{cid}", f"How much has the customer {name} spent in total across all their orders? Give the amount with two decimals.", round(sum(total(o) for o in mine), 2)))
        units = {}
        for o in mine:
            for i in o["items"]:
                c = products[i["sku"]]["category"]
                units[c] = units.get(c, 0) + i["qty"]
        top = sorted(units, key=lambda c: -units[c])
        if len(top) == 1 or units[top[0]] > units[top[1]]:
            tasks.append((f"category-{cid}", f"From which product category has the customer {name} bought the most units?", top[0]))
        big = max(mine, key=total)
        tasks.append((f"largest-{cid}", f"Which order of the customer {name} has the highest total value? Answer with the order id.", big["id"]))
        tasks.append((f"count-{cid}", f"How many units in total (all products together) has the customer {name} ordered?", sum(i["qty"] for o in mine for i in o["items"])))
    for oid in sorted(orders)[3::7][:4]:
        o = orders[oid]
        tasks.append((f"email-{oid}", f"What is the email address of the customer who placed order {oid}?", customers[o["customer_id"]]["email"]))
        dear = max(o["items"], key=lambda i: products[i["sku"]]["price"])
        tasks.append((f"priciest-{oid}", f"What is the name of the product with the highest unit price in order {oid}?", products[dear["sku"]]["name"]))
    # The whole shop: every customer, order and product (40 to 60 calls).
    spent = {c: round(sum(total(o) for o in by_customer[c]), 2) for c in customers}
    rank = sorted(spent, key=lambda c: -spent[c])
    if spent[rank[0]] - spent[rank[1]] > 0.02:
        tasks.append(("all-top-spender", "Which customer has spent the most in total across all their orders? Answer with the customer's full name.", customers[rank[0]]["name"]))
    sold = {}
    for o in orders.values():
        for i in o["items"]:
            sold[i["sku"]] = sold.get(i["sku"], 0) + i["qty"]
    top = sorted(sold, key=lambda s: -sold[s])
    if sold[top[0]] > sold[top[1]]:
        tasks.append(("all-top-product", "Which product has sold the most units across all orders of all customers? Answer with the product name.", products[top[0]]["name"]))
    garden = round(sum(i["qty"] * products[i["sku"]]["price"] for o in orders.values() for i in o["items"] if products[i["sku"]]["category"] == "garden"), 2)
    tasks.append(("all-garden-revenue", "What is the total revenue (quantity times unit price) of products in the category 'garden' across all orders of all customers? Two decimals.", garden))
    buyers = {o["customer_id"] for o in orders.values() for i in o["items"] if products[i["sku"]]["name"] == "whisk"}
    tasks.append(("all-whisk-buyers", "How many different customers have ordered the product named 'whisk'?", len(buyers)))
    tasks.append(("all-average-order", "What is the average total value of an order, over all orders of all customers? Two decimals.", round(sum(total(o) for o in orders.values()) / len(orders), 2)))
    big = sorted(orders.values(), key=lambda o: -total(o))
    if total(big[0]) - total(big[1]) > 0.02:
        tasks.append(("all-largest-order", "Which customer placed the single most valuable order of the whole shop? Answer with the customer's full name.", customers[big[0]["customer_id"]]["name"]))
    return tasks


CHAIN_TOOLS = [
    ("list_customers", "Every customer's id and name.", {}),
    ("find_customer", "Look a customer up by full name.", {"name": "string"}),
    ("list_orders", "The ids of a customer's orders.", {"customer_id": "string"}),
    ("get_order", "One order: its customer id and its items (sku, qty).", {"order_id": "string"}),
    ("get_product", "One product: name, category and unit price.", {"sku": "string"}),
    ("get_customer", "One customer by id: name and email.", {"customer_id": "string"}),
]


def chain_call(name, args):
    customers, orders, products = database()
    if name == "list_customers":
        return [{"id": c["id"], "name": c["name"]} for c in customers.values()]
    if name == "find_customer":
        hit = [c for c in customers.values() if c["name"].lower() == str(args["name"]).strip().lower()]
        return hit[0] if hit else {"error": "no such customer"}
    if name == "list_orders":
        if args["customer_id"] not in customers:
            return {"error": "no such customer id"}
        return [o["id"] for o in orders.values() if o["customer_id"] == args["customer_id"]]
    if name == "get_order":
        return orders.get(args["order_id"], {"error": "no such order"})
    if name == "get_product":
        return products.get(args["sku"], {"error": "no such product"})
    if name == "get_customer":
        return customers.get(args["customer_id"], {"error": "no such customer id"})
    raise KeyError(name)


# --- calls: one turn, what Hermes exact match does not cover ------------------------------
_S, _N, _I = "string", "number", "integer"
CALL_TOOLS = [
    ("get_weather", "Current weather in a city.", {"city": _S, "unit": ["celsius", "fahrenheit"]}),
    ("send_email", "Send an email.", {"to": [_S], "subject": _S, "body": _S}),
    ("create_event", "Put an event with a start time and a length on the calendar.", {"title": _S, "date": _S, "start": _S, "duration_minutes": _I}),
    ("set_reminder", "A one-off reminder at a moment, without a duration.", {"text": _S, "date": _S, "time": _S}),
    ("search_flights", "Search flights.", {"origin": _S, "destination": _S, "date": _S, "max_stops": _I}),
    ("convert_currency", "Convert an amount between currencies (ISO codes).", {"amount": _N, "from_currency": _S, "to_currency": _S}),
    ("translate", "Translate text.", {"text": _S, "target_language": _S}),
    ("get_stock_price", "Latest price of a ticker.", {"ticker": _S}),
]
# (prompt, expected calls [(name, {arg: value})]; [] = answer without a tool)
CALLS = [
    ("What's the weather in Paris and in Tokyo right now, in celsius?", [("get_weather", {"city": "Paris", "unit": "celsius"}), ("get_weather", {"city": "Tokyo", "unit": "celsius"})]),
    ("Weather in Chicago in fahrenheit please.", [("get_weather", {"city": "Chicago", "unit": "fahrenheit"})]),
    ("Convert 2500.50 USD to EUR and also to JPY.", [("convert_currency", {"amount": 2500.5, "from_currency": "USD", "to_currency": "EUR"}), ("convert_currency", {"amount": 2500.5, "from_currency": "USD", "to_currency": "JPY"})]),
    ("Book 'Design review' on my calendar on 2027-03-14 at 15:30 for an hour and a half.", [("create_event", {"title": "Design review", "date": "2027-03-14", "start": "15:30", "duration_minutes": 90})]),
    ("Remind me on 2027-01-05 at 08:00 to call the dentist.", [("set_reminder", {"date": "2027-01-05", "time": "08:00"})]),
    ("Email ana@example.org and li@example.org with the subject 'Offsite' and the body 'Agenda attached.'", [("send_email", {"to": ["ana@example.org", "li@example.org"], "subject": "Offsite", "body": "Agenda attached."})]),
    ("Find me nonstop flights from LIS to AMS on 2027-06-02.", [("search_flights", {"origin": "LIS", "destination": "AMS", "date": "2027-06-02", "max_stops": 0})]),
    ("Flights from SFO to NRT on 2027-09-10 with at most one stop.", [("search_flights", {"origin": "SFO", "destination": "NRT", "date": "2027-09-10", "max_stops": 1})]),
    ("How do you say 'good morning' in Portuguese? Use the tool.", [("translate", {"text": "good morning", "target_language": "Portuguese"})]),
    ("What are NVDA and AMD trading at?", [("get_stock_price", {"ticker": "NVDA"}), ("get_stock_price", {"ticker": "AMD"})]),
    ("Block two hours for 'Deep work' on 2027-02-01 starting 09:00, and remind me at 08:45 that day to silence my phone.", [("create_event", {"title": "Deep work", "date": "2027-02-01", "start": "09:00", "duration_minutes": 120}), ("set_reminder", {"date": "2027-02-01", "time": "08:45"})]),
    ("What is the capital of Australia?", []),
    ("Explain in two sentences what a mutex is.", []),
    ("Thanks, that's everything for today.", []),
    ("Write a haiku about autumn rain.", []),
    ("Which of your tools could book a meeting? Just tell me its name, don't call it.", []),
]
CALLS += H.CALLS
