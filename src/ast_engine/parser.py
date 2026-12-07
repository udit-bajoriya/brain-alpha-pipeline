"""Single-expression FastExpr lexer, parser, and AST nodes (FIX-02)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator


class FastExprSyntaxError(ValueError):
    """Raised when a FastExpr expression violates Phase 1 single-expression grammar."""


@dataclass(frozen=True)
class Token:
    kind: str  # NUMBER, IDENT, OP, LPAREN, RPAREN, COMMA, EQ, EOF
    value: str
    pos: int


class ASTNode:
    """Base class for FastExpr AST nodes."""


@dataclass(frozen=True)
class NumberNode(ASTNode):
    value: float
    raw: str


@dataclass(frozen=True)
class IdentifierNode(ASTNode):
    name: str


@dataclass(frozen=True)
class UnaryOpNode(ASTNode):
    op: str
    operand: ASTNode


@dataclass(frozen=True)
class BinaryOpNode(ASTNode):
    op: str
    left: ASTNode
    right: ASTNode


@dataclass(frozen=True)
class CallNode(ASTNode):
    name: str
    args: tuple[ASTNode, ...]
    kwargs: tuple[tuple[str, ASTNode], ...] = ()


_TWO_CHAR_OPS = ("<=", ">=", "==", "!=", "&&", "||")
_SINGLE_CHAR_OPS = set("+-*/^<>!")

_PRECEDENCE = {
    "||": 1,
    "&&": 2,
    "==": 3,
    "!=": 3,
    "<": 4,
    "<=": 4,
    ">": 4,
    ">=": 4,
    "+": 5,
    "-": 5,
    "*": 6,
    "/": 6,
    "^": 7,
}


def tokenize(expr: str) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == ";":
            raise FastExprSyntaxError(
                f"Multi-statement ';' is disallowed in Phase 1 single-expression AST (pos {i})"
            )
        if expr[i : i + 2] in _TWO_CHAR_OPS:
            tokens.append(Token("OP", expr[i : i + 2], i))
            i += 2
            continue
        if ch == "=":
            tokens.append(Token("EQ", "=", i))
            i += 1
            continue
        if ch == "(":
            tokens.append(Token("LPAREN", "(", i))
            i += 1
            continue
        if ch == ")":
            tokens.append(Token("RPAREN", ")", i))
            i += 1
            continue
        if ch == ",":
            tokens.append(Token("COMMA", ",", i))
            i += 1
            continue
        if ch in _SINGLE_CHAR_OPS:
            tokens.append(Token("OP", ch, i))
            i += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and expr[i + 1].isdigit()):
            start = i
            while i < n and (expr[i].isdigit() or expr[i] == "."):
                i += 1
            if i < n and expr[i] in ("e", "E"):
                i += 1
                if i < n and expr[i] in ("+", "-"):
                    i += 1
                if i >= n or not expr[i].isdigit():
                    raise FastExprSyntaxError(f"Malformed scientific literal at pos {start}")
                while i < n and expr[i].isdigit():
                    i += 1
            raw = expr[start:i]
            tokens.append(Token("NUMBER", raw, start))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (expr[i].isalnum() or expr[i] == "_"):
                i += 1
            tokens.append(Token("IDENT", expr[start:i], start))
            continue
        raise FastExprSyntaxError(f"Unexpected character '{ch}' at pos {i}")
    tokens.append(Token("EOF", "", n))
    return tokens


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> Token:
        return self.tokens[self.pos]

    def consume(self, kind: str | None = None) -> Token:
        tok = self.tokens[self.pos]
        if kind is not None and tok.kind != kind:
            raise FastExprSyntaxError(
                f"Expected {kind}, got {tok.kind} ('{tok.value}') at pos {tok.pos}"
            )
        self.pos += 1
        return tok

    def parse(self) -> ASTNode:
        if self.peek().kind == "EOF":
            raise FastExprSyntaxError("Empty expression")
        node = self._parse_or()
        if self.peek().kind == "EQ":
            raise FastExprSyntaxError(
                "Variable assignment '=' is disallowed outside function keyword args"
            )
        if self.peek().kind != "EOF":
            tok = self.peek()
            raise FastExprSyntaxError(f"Unexpected token '{tok.value}' at pos {tok.pos}")
        return node

    def _parse_or(self) -> ASTNode:
        node = self._parse_and()
        while self.peek().kind == "OP" and self.peek().value == "||":
            op = self.consume().value
            node = BinaryOpNode(op, node, self._parse_and())
        return node

    def _parse_and(self) -> ASTNode:
        node = self._parse_eq()
        while self.peek().kind == "OP" and self.peek().value == "&&":
            op = self.consume().value
            node = BinaryOpNode(op, node, self._parse_eq())
        return node

    def _parse_eq(self) -> ASTNode:
        node = self._parse_cmp()
        while self.peek().kind == "OP" and self.peek().value in ("==", "!="):
            op = self.consume().value
            node = BinaryOpNode(op, node, self._parse_cmp())
        return node

    def _parse_cmp(self) -> ASTNode:
        node = self._parse_add()
        while self.peek().kind == "OP" and self.peek().value in ("<", "<=", ">", ">="):
            op = self.consume().value
            node = BinaryOpNode(op, node, self._parse_add())
        return node

    def _parse_add(self) -> ASTNode:
        node = self._parse_mul()
        while self.peek().kind == "OP" and self.peek().value in ("+", "-"):
            op = self.consume().value
            node = BinaryOpNode(op, node, self._parse_mul())
        return node

    def _parse_mul(self) -> ASTNode:
        node = self._parse_pow()
        while self.peek().kind == "OP" and self.peek().value in ("*", "/"):
            op = self.consume().value
            node = BinaryOpNode(op, node, self._parse_pow())
        return node

    def _parse_pow(self) -> ASTNode:
        node = self._parse_unary()
        if self.peek().kind == "OP" and self.peek().value == "^":
            op = self.consume().value
            node = BinaryOpNode(op, node, self._parse_pow())
        return node

    def _parse_unary(self) -> ASTNode:
        if self.peek().kind == "OP" and self.peek().value in ("-", "+", "!"):
            op = self.consume().value
            return UnaryOpNode(op, self._parse_unary())
        return self._parse_primary()

    def _parse_primary(self) -> ASTNode:
        tok = self.peek()
        if tok.kind == "NUMBER":
            self.consume()
            return NumberNode(float(tok.value), tok.value)
        if tok.kind == "IDENT":
            self.consume()
            if self.peek().kind == "LPAREN":
                return self._parse_call(tok.value)
            return IdentifierNode(tok.value)
        if tok.kind == "LPAREN":
            self.consume("LPAREN")
            inner = self._parse_or()
            self.consume("RPAREN")
            return inner
        raise FastExprSyntaxError(f"Unexpected token '{tok.value}' ({tok.kind}) at pos {tok.pos}")

    def _parse_call(self, name: str) -> CallNode:
        self.consume("LPAREN")
        args: list[ASTNode] = []
        kwargs: list[tuple[str, ASTNode]] = []
        if self.peek().kind != "RPAREN":
            while True:
                if (
                    self.peek().kind == "IDENT"
                    and self.pos + 1 < len(self.tokens)
                    and self.tokens[self.pos + 1].kind == "EQ"
                ):
                    kw_name = self.consume("IDENT").value
                    self.consume("EQ")
                    kw_val = self._parse_or()
                    kwargs.append((kw_name, kw_val))
                else:
                    if kwargs:
                        raise FastExprSyntaxError(
                            f"Positional arg cannot follow keyword arg in call '{name}'"
                        )
                    args.append(self._parse_or())
                if self.peek().kind == "COMMA":
                    self.consume("COMMA")
                    continue
                break
        self.consume("RPAREN")
        return CallNode(name=name, args=tuple(args), kwargs=tuple(kwargs))


def parse_expr(expr: str) -> ASTNode:
    tokens = tokenize(expr.strip())
    return _Parser(tokens).parse()


def to_expr(node: ASTNode, parent_prec: int = 0) -> str:
    if isinstance(node, NumberNode):
        return node.raw
    if isinstance(node, IdentifierNode):
        return node.name
    if isinstance(node, UnaryOpNode):
        inner = to_expr(node.operand, 8)
        if isinstance(node.operand, BinaryOpNode):
            return f"{node.op}({inner})"
        if node.op == "-" and isinstance(node.operand, UnaryOpNode):
            return f"{node.op}({inner})"
        return f"{node.op}{inner}"
    if isinstance(node, BinaryOpNode):
        prec = _PRECEDENCE[node.op]
        left_s = to_expr(node.left, prec)
        right_prec = prec + (1 if node.op in ("-", "/") else 0)
        right_s = to_expr(node.right, right_prec)
        rendered = f"{left_s} {node.op} {right_s}"
        if prec < parent_prec:
            return f"({rendered})"
        return rendered
    if isinstance(node, CallNode):
        parts = [to_expr(a) for a in node.args]
        parts.extend(f"{k}={to_expr(v)}" for k, v in node.kwargs)
        return f"{node.name}({', '.join(parts)})"
    raise TypeError(f"Unknown ASTNode: {type(node)}")


def iter_nodes(node: ASTNode) -> Iterator[ASTNode]:
    yield node
    if isinstance(node, UnaryOpNode):
        yield from iter_nodes(node.operand)
    elif isinstance(node, BinaryOpNode):
        yield from iter_nodes(node.left)
        yield from iter_nodes(node.right)
    elif isinstance(node, CallNode):
        for a in node.args:
            yield from iter_nodes(a)
        for _, v in node.kwargs:
            yield from iter_nodes(v)
