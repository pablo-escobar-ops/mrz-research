r"""Regular expressions compiled to deterministic automata over the MRZ alphabet.

Regex biasing (Shi et al., "Improving Structured Text Recognition with Regular Expression
Biasing", Microsoft, arXiv:2111.06738, Sec. III) compiles a regex into an unweighted
transducer R (Thompson construction, then determinization) and weights every character with
``alpha`` (``T_r = S_alpha o R``). The paper uses Thrax/OpenFst; this module is a small
dependency-free equivalent for the regex subset that MRZ grammars need:

* literals (``P``, ``<``; ``\\`` escapes a metacharacter), ``.`` (any alphabet symbol);
* classes ``[A-Z0-9<]`` with ranges and negation ``[^...]``;
* quantifiers ``?``, ``*``, ``+``, ``{n}``, ``{m,n}``; alternation ``|``; groups ``( )``.

Matching is always against the **whole** string (an MRZ line), as in a WFST whose final
states end the line. ``mrz_line_regex`` builds the ICAO 9303 line grammars from the field
layouts, per line position, without knowing the document format.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from mrz.core.alphabet import MRZ_ALPHABET

_SPECIAL = set("()[]{}|?*+.\\")


class RegexError(ValueError):
    """The regex cannot be parsed or uses symbols outside the alphabet."""


# --- NFA (Thompson construction) -----------------------------------------------------------


@dataclass(slots=True)
class _Nfa:
    """Thompson NFA: ``edges[s]`` = list of (symbol set or None for epsilon, target)."""

    edges: list[list[tuple[frozenset[str] | None, int]]] = field(default_factory=list)

    def state(self) -> int:
        self.edges.append([])
        return len(self.edges) - 1

    def add(self, src: int, symbols: frozenset[str] | None, dst: int) -> None:
        self.edges[src].append((symbols, dst))


Fragment = tuple[int, int]  # (start, accept) of a sub-automaton


class _Parser:
    """Recursive-descent parser emitting Thompson fragments into ``nfa``."""

    def __init__(self, pattern: str, alphabet: str, nfa: _Nfa) -> None:
        self.p, self.i, self.alphabet, self.nfa = pattern, 0, alphabet, nfa

    def peek(self) -> str | None:
        return self.p[self.i] if self.i < len(self.p) else None

    def take(self) -> str:
        if self.i >= len(self.p):
            raise RegexError(f"unexpected end of regex {self.p!r}")
        ch = self.p[self.i]
        self.i += 1
        return ch

    def parse(self) -> Fragment:
        frag = self.alternation()
        if self.i != len(self.p):
            raise RegexError(f"unexpected {self.p[self.i]!r} at {self.i} in {self.p!r}")
        return frag

    def alternation(self) -> Fragment:
        branches = [self.sequence()]
        while self.peek() == "|":
            self.take()
            branches.append(self.sequence())
        if len(branches) == 1:
            return branches[0]
        start, accept = self.nfa.state(), self.nfa.state()
        for s, a in branches:
            self.nfa.add(start, None, s)
            self.nfa.add(a, None, accept)
        return start, accept

    def sequence(self) -> Fragment:
        start = accept = self.nfa.state()
        while self.peek() not in (None, "|", ")"):
            s, a = self.quantified()
            self.nfa.add(accept, None, s)
            accept = a
        return start, accept

    def quantified(self) -> Fragment:
        begin = self.i
        frag = self.atom()
        end = self.i
        nxt = self.peek()
        if nxt in ("?", "*", "+"):
            self.take()
            lo, hi = {"?": (0, 1), "*": (0, None), "+": (1, None)}[nxt]
        elif nxt == "{":
            lo, hi = self.bounds()
        else:
            return frag
        # Every copy of the atom needs its own states: the first copy is the fragment just
        # parsed, further copies re-parse the atom's text.
        unused = [frag]

        def copy() -> Fragment:
            return unused.pop() if unused else self.reparse(begin, end)

        start = accept = self.nfa.state()
        for _ in range(lo):  # mandatory copies, chained
            s, a = copy()
            self.nfa.add(accept, None, s)
            accept = a
        out = self.nfa.state()
        self.nfa.add(accept, None, out)  # done after the mandatory part
        if hi is None:  # one looping copy
            s, a = copy()
            self.nfa.add(accept, None, s)
            self.nfa.add(a, None, s)
            self.nfa.add(a, None, out)
        else:  # optional copies, each may end the repetition
            for _ in range(hi - lo):
                s, a = copy()
                self.nfa.add(accept, None, s)
                self.nfa.add(a, None, out)
                accept = a
        return start, out

    def reparse(self, begin: int, end: int) -> Fragment:
        sub = _Parser(self.p[begin:end], self.alphabet, self.nfa)
        frag = sub.atom()
        if sub.i != end - begin:
            raise RegexError(f"cannot repeat {self.p[begin:end]!r}")
        return frag

    def bounds(self) -> tuple[int, int | None]:
        self.take()  # {
        text = ""
        while self.peek() not in ("}", None):
            text += self.take()
        if self.take() != "}":
            raise RegexError("unterminated {")
        try:
            if "," in text:
                lo_s, hi_s = text.split(",", 1)
                lo, hi = int(lo_s), (int(hi_s) if hi_s.strip() else None)
            else:
                lo = hi = int(text)
        except ValueError as exc:
            raise RegexError(f"bad repetition {{{text}}}") from exc
        if lo < 0 or (hi is not None and hi < lo):
            raise RegexError(f"bad repetition {{{text}}}")
        return lo, hi

    def symbols(self, chars: Iterable[str]) -> frozenset[str]:
        out = frozenset(chars)
        bad = sorted(out - set(self.alphabet))
        if bad:
            raise RegexError(f"symbols {bad} are not in the alphabet")
        return out

    def atom(self) -> Fragment:
        ch = self.take()
        if ch == "(":
            frag = self.alternation()
            if self.take() != ")":
                raise RegexError("unbalanced (")
            return frag
        if ch == "[":
            return self.single(self.char_class())
        if ch == ".":
            return self.single(frozenset(self.alphabet))
        if ch == "\\":
            return self.single(self.symbols(self.take()))
        if ch in _SPECIAL:
            raise RegexError(f"unexpected {ch!r} at {self.i - 1} in {self.p!r}")
        return self.single(self.symbols(ch))

    def char_class(self) -> frozenset[str]:
        negate = self.peek() == "^"
        if negate:
            self.take()
        chars: set[str] = set()
        while self.peek() != "]":
            lo = self.take()
            if lo == "\\":
                lo = self.take()
            if self.peek() == "-" and self.p[self.i + 1 : self.i + 2] not in ("]", ""):
                self.take()
                hi = self.take()
                if ord(hi) < ord(lo):
                    raise RegexError(f"bad range {lo}-{hi}")
                chars.update(chr(c) for c in range(ord(lo), ord(hi) + 1))
            else:
                chars.add(lo)
        self.take()  # ]
        if negate:
            return frozenset(set(self.alphabet) - chars)
        return self.symbols(chars)

    def single(self, symbols: frozenset[str]) -> Fragment:
        start, accept = self.nfa.state(), self.nfa.state()
        self.nfa.add(start, symbols, accept)
        return start, accept


# --- DFA -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Dfa:
    """Deterministic automaton over ``alphabet``; state 0 is the start state.

    Attributes:
        alphabet: Symbols, in label order.
        transitions: ``transitions[state][symbol] = next state`` (missing: no transition).
        finals: Accepting states.
    """

    alphabet: str
    transitions: tuple[dict[str, int], ...]
    finals: frozenset[int]

    @property
    def n_states(self) -> int:
        """Number of states."""
        return len(self.transitions)

    def accepts(self, text: str) -> bool:
        """True if the whole of ``text`` matches."""
        state = 0
        for ch in text:
            nxt = self.transitions[state].get(ch)
            if nxt is None:
                return False
            state = nxt
        return state in self.finals


def _closure(nfa: _Nfa, states: Iterable[int]) -> frozenset[int]:
    stack, seen = list(states), set(states)
    while stack:
        s = stack.pop()
        for symbols, dst in nfa.edges[s]:
            if symbols is None and dst not in seen:
                seen.add(dst)
                stack.append(dst)
    return frozenset(seen)


def compile_regex(pattern: str, alphabet: str = MRZ_ALPHABET) -> Dfa:
    """Compile ``pattern`` (whole-string match) into a DFA over ``alphabet``.

    Raises:
        RegexError: on a syntax error or a symbol outside ``alphabet``.
    """
    nfa = _Nfa()
    start, accept = _Parser(pattern, alphabet, nfa).parse()
    first = _closure(nfa, [start])
    index = {first: 0}
    order = [first]
    transitions: list[dict[str, int]] = []
    for subset in order:  # grows while iterating: subset construction
        moves: dict[str, int] = {}
        for ch in alphabet:
            targets = [dst for s in subset for sym, dst in nfa.edges[s] if sym and ch in sym]
            if not targets:
                continue
            nxt = _closure(nfa, targets)
            if nxt not in index:
                index[nxt] = len(order)
                order.append(nxt)
            moves[ch] = index[nxt]
        transitions.append(moves)
    finals = frozenset(i for i, subset in enumerate(order) if accept in subset)
    return Dfa(alphabet, tuple(transitions), finals)


# --- ICAO 9303 line grammars ----------------------------------------------------------------

A = "[A-Z]"  # letter
AF = "[A-Z<]"  # letter or filler
N = "[0-9]"  # digit (check digits, dates)
NF = "[0-9<]"  # digit or filler (unknown date parts, empty-field check digits)
ANF = "[A-Z0-9<]"  # any MRZ symbol
SEX = "[MFX<]"


def _line2_two_line(tail: str) -> str:
    """Line 2 of TD2/TD3/MRV-A/MRV-B up to the expiry check digit, then ``tail``."""
    return f"{ANF}{{9}}{N}{AF}{{3}}{NF}{{6}}{N}{SEX}{N}{{6}}{N}{tail}"


# (format, line index) -> regex of that line (ICAO 9303 Parts 4-7).
LINE_REGEXES: dict[tuple[str, int], str] = {
    ("TD3", 0): f"P{AF}{AF}{{3}}{AF}{{39}}",
    ("TD3", 1): _line2_two_line(f"{ANF}{{14}}{NF}{N}"),
    ("MRVA", 0): f"V{AF}{AF}{{3}}{AF}{{39}}",
    ("MRVA", 1): _line2_two_line(f"{ANF}{{16}}"),
    ("TD2", 0): f"{A}{AF}{AF}{{3}}{AF}{{31}}",
    ("TD2", 1): _line2_two_line(f"{ANF}{{7}}{N}"),
    ("MRVB", 0): f"V{AF}{AF}{{3}}{AF}{{31}}",
    ("MRVB", 1): _line2_two_line(f"{ANF}{{8}}"),
    ("TD1", 0): f"{A}{AF}{AF}{{3}}{ANF}{{9}}{NF}{ANF}{{15}}",
    ("TD1", 1): f"{NF}{{6}}{N}{SEX}{N}{{6}}{N}{AF}{{3}}{ANF}{{11}}{N}",
    ("TD1", 2): f"{AF}{{30}}",
}

_FORMATS_BY_LINES: dict[int, tuple[str, ...]] = {2: ("TD3", "MRVA", "TD2", "MRVB"), 3: ("TD1",)}


def mrz_line_regex(line_index: int, n_lines: int, formats: Sequence[str] | None = None) -> str:
    """Regex for line ``line_index`` of an ``n_lines``-line MRZ, any compatible format.

    Only geometry is used (which the pipeline knows before reading): 2-line blocks may be
    TD3, MRV-A, TD2 or MRV-B; 3-line blocks are TD1.

    Raises:
        ValueError: for an unsupported line count or index.
    """
    candidates = formats if formats is not None else _FORMATS_BY_LINES.get(n_lines, ())
    patterns = [
        LINE_REGEXES[(f, line_index)] for f in candidates if (f, line_index) in LINE_REGEXES
    ]
    if not patterns:
        raise ValueError(f"no MRZ grammar for line {line_index} of {n_lines}")
    return "|".join(f"({p})" for p in patterns)
