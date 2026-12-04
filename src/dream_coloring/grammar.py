"""Bounded priority-key language.

A generated key is tokenized and parsed by the code below into a small tree,
then interpreted by closures built from that tree. Generated text is never
passed to eval, exec, compile, an import or a subprocess.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

VARIABLES = ("sat", "deg", "rdeg", "cdeg", "free", "ncolors", "n",
             "nsatmax", "nsatsum", "ndegmax", "ndegsum", "nrdegsum")
INDEX = {name: position for position, name in enumerate(VARIABLES)}
NEIGHBOR_VARIABLES = frozenset({"nsatmax", "nsatsum", "ndegmax", "ndegsum", "nrdegsum"})
FUNCTIONS = {"min": (2, 4), "max": (2, 4), "abs": (1, 1), "div": (2, 2)}
COMPARISONS = ("<=", ">=", "==", "!=", "<", ">")
LIMITS = {"characters": 300, "components": 3, "nodes": 48, "constant": 1000, "parentheses": 32}
_ALLOWED = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_ \t\n+-*(),<>=!")
_DIGITS = frozenset("0123456789")
_NAME_START = frozenset("abcdefghijklmnopqrstuvwxyz_")
_NAME_REST = _NAME_START | _DIGITS


class GrammarError(ValueError):
    """The key is outside the frozen language or its bounds."""


def tokenize(text):
    if not isinstance(text, str):
        raise GrammarError("the key must be a string")
    if len(text) > LIMITS["characters"]:
        raise GrammarError(f"the key has {len(text)} characters, more than {LIMITS['characters']}")
    outside = sorted(set(text) - _ALLOWED)
    if outside:
        raise GrammarError(f"characters outside the grammar: {''.join(outside)[:20]!r}")
    tokens, position = [], 0
    while position < len(text):
        char = text[position]
        if char in " \t\n":
            position += 1
        elif char in _DIGITS:
            end = position
            while end < len(text) and text[end] in _DIGITS:
                end += 1
            if end < len(text) and text[end] in _NAME_START:
                raise GrammarError(f"a name cannot follow a number at {position}")
            value = int(text[position:end])
            if value > LIMITS["constant"]:
                raise GrammarError(f"constant {value} exceeds {LIMITS['constant']}")
            tokens.append(("int", value, position))
            position = end
        elif char in _NAME_START:
            end = position
            while end < len(text) and text[end] in _NAME_REST:
                end += 1
            name = text[position:end]
            if name not in INDEX and name not in FUNCTIONS:
                raise GrammarError(f"unknown name {name!r}")
            tokens.append(("name", name, position))
            position = end
        elif text[position:position + 2] in ("<=", ">=", "==", "!="):
            tokens.append(("op", text[position:position + 2], position))
            position += 2
        elif char in "+-*(),<>":
            tokens.append(("op", char, position))
            position += 1
        else:
            raise GrammarError(f"unexpected {char!r} at {position}")
    if not tokens:
        raise GrammarError("the key is empty")
    return tokens


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.index = 0
        self.nesting = 0

    def peek(self, value=None):
        if self.index >= len(self.tokens):
            return None
        token = self.tokens[self.index]
        if value is not None:
            return token if token[0] in ("op", "name") and token[1] == value else None
        return token

    def take(self, value):
        token = self.peek(value)
        if token is None:
            found = self.peek()
            where = f"at {found[2]}" if found else "at the end"
            raise GrammarError(f"expected {value!r} {where}")
        self.index += 1
        return token

    def open(self):
        self.take("(")
        self.nesting += 1
        if self.nesting > LIMITS["parentheses"]:
            raise GrammarError(f"more than {LIMITS['parentheses']} nested parentheses")

    def close(self):
        self.take(")")
        self.nesting -= 1

    def end(self):
        if self.peek() is not None:
            raise GrammarError(f"unexpected {self.peek()[1]!r} at {self.peek()[2]}")

    def key(self):
        if self.peek("("):
            start = self.index
            try:
                self.open()
                components = self.components()
                self.close()
                self.end()
                if len(components) >= 2:
                    return components
            except GrammarError:
                pass
            self.index, self.nesting = start, 0
        components = self.components()
        self.end()
        return components

    def components(self):
        items = [self.expression()]
        while self.peek(","):
            self.take(",")
            items.append(self.expression())
        if len(items) > LIMITS["components"]:
            raise GrammarError(f"more than {LIMITS['components']} expressions")
        return items

    def expression(self):
        left = self.sum()
        token = self.peek()
        if token and token[0] == "op" and token[1] in COMPARISONS:
            self.index += 1
            right = self.sum()
            following = self.peek()
            if following and following[0] == "op" and following[1] in COMPARISONS:
                raise GrammarError(f"chained comparison at {following[2]}")
            return ("cmp", token[1], left, right)
        return left

    def sum(self):
        node = self.term()
        while True:
            token = self.peek()
            if token and token[0] == "op" and token[1] in "+-":
                self.index += 1
                node = ("add" if token[1] == "+" else "sub", node, self.term())
            else:
                return node

    def term(self):
        node = self.unary()
        while self.peek("*"):
            self.take("*")
            node = ("mul", node, self.unary())
        return node

    def unary(self):
        if self.peek("-"):
            self.take("-")
            return ("neg", self.unary())
        return self.atom()

    def atom(self):
        token = self.peek()
        if token is None:
            raise GrammarError("the key ends early")
        kind, value, position = token
        if kind == "int":
            self.index += 1
            return ("const", value)
        if kind == "name" and value in INDEX:
            self.index += 1
            return ("var", value)
        if kind == "name":
            self.index += 1
            self.open()
            arguments = [self.expression()]
            while self.peek(","):
                self.take(",")
                arguments.append(self.expression())
            self.close()
            low, high = FUNCTIONS[value]
            if not low <= len(arguments) <= high:
                raise GrammarError(f"{value} takes {low} to {high} arguments, got {len(arguments)}")
            return ("call", value, tuple(arguments))
        if value == "(":
            self.open()
            node = self.expression()
            self.close()
            return node
        raise GrammarError(f"unexpected {value!r} at {position}")


def nodes(node):
    kind = node[0]
    if kind in ("const", "var"):
        return 1
    if kind == "neg":
        return 1 + nodes(node[1])
    if kind == "cmp":
        return 1 + nodes(node[2]) + nodes(node[3])
    if kind == "call":
        return 1 + sum(nodes(argument) for argument in node[2])
    return 1 + nodes(node[1]) + nodes(node[2])


def variables(node):
    kind = node[0]
    if kind == "var":
        return {node[1]}
    if kind == "const":
        return set()
    if kind == "neg":
        return variables(node[1])
    if kind == "cmp":
        return variables(node[2]) | variables(node[3])
    if kind == "call":
        return set().union(*(variables(argument) for argument in node[2]))
    return variables(node[1]) | variables(node[2])


def canonical(node):
    """Whitespace, redundant parentheses and tuple brackets ignored; names and constants kept."""
    kind = node[0]
    if kind == "const":
        return str(node[1])
    if kind == "var":
        return node[1]
    if kind == "neg":
        return f"neg({canonical(node[1])})"
    if kind == "cmp":
        return f"cmp{node[1]}({canonical(node[2])},{canonical(node[3])})"
    if kind == "call":
        return f"{node[1]}({','.join(canonical(argument) for argument in node[2])})"
    return f"{kind}({canonical(node[1])},{canonical(node[2])})"


_COMPARE = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
            ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b}


def _build(node):
    kind = node[0]
    if kind == "const":
        value = node[1]
        return lambda x: value
    if kind == "var":
        position = INDEX[node[1]]
        return lambda x: x[position]
    if kind == "neg":
        inner = _build(node[1])
        return lambda x: -inner(x)
    if kind == "cmp":
        test, left, right = _COMPARE[node[1]], _build(node[2]), _build(node[3])
        return lambda x: 1 if test(left(x), right(x)) else 0
    if kind == "call":
        arguments = [_build(argument) for argument in node[2]]
        if node[1] == "min":
            return lambda x: min(argument(x) for argument in arguments)
        if node[1] == "max":
            return lambda x: max(argument(x) for argument in arguments)
        if node[1] == "abs":
            return lambda x: abs(arguments[0](x))
        numerator, denominator = arguments

        def divide(x):
            bottom = denominator(x)
            return numerator(x) // bottom if bottom else 0
        return divide
    left, right = _build(node[1]), _build(node[2])
    if kind == "add":
        return lambda x: left(x) + right(x)
    if kind == "sub":
        return lambda x: left(x) - right(x)
    return lambda x: left(x) * right(x)


@dataclass(frozen=True)
class Key:
    text: str
    components: tuple
    canonical: str
    sha256: str
    variables: frozenset
    node_count: int

    def functions(self):
        return tuple(_build(component) for component in self.components)

    def record(self):
        return {"text": self.text, "canonical": self.canonical, "sha256": self.sha256,
                "components": len(self.components), "nodes": self.node_count,
                "variables": sorted(self.variables)}


def parse(text):
    tokens = tokenize(text)
    components = tuple(_Parser(tokens).key())
    count = sum(nodes(component) for component in components)
    if count > LIMITS["nodes"]:
        raise GrammarError(f"{count} operands and operators, more than {LIMITS['nodes']}")
    form = "(" + ",".join(canonical(component) for component in components) + ")"
    return Key(text=text, components=components, canonical=form,
               sha256=hashlib.sha256(form.encode("utf-8")).hexdigest(),
               variables=frozenset().union(*(variables(component) for component in components)),
               node_count=count)


def specification():
    """Everything that defines the language, hashed into the manifest."""
    return json.loads(json.dumps({"variables": VARIABLES, "functions": FUNCTIONS, "comparisons": COMPARISONS,
                                  "limits": LIMITS, "characters": "".join(sorted(_ALLOWED)),
                                  "operators": ["+", "-", "*", "unary -"], "comparison_value": [1, 0],
                                  "division": "floor, 0 when the divisor is 0",
                                  "neighbor_aggregates": "over uncolored neighbors, 0 when there is none",
                                  "selection": "largest key tuple, ties to the smallest vertex number",
                                  "color": "smallest color absent from colored neighbors"}))
