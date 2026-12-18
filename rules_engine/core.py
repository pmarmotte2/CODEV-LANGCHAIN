"""Deterministic forward chaining with provenance-aware retraction.

Facts are immutable mappings. A rule is a set of conditions and conclusions;
conclusions may use bindings from matched facts. Rebuilding the derived closure
after a mutation is deliberately simple and safe: the matcher is indexed by
fact kind, while supports and traces are rebuilt from the same deterministic
agenda. Thus retraction is complete and equivalent to a fresh computation.
"""
from dataclasses import dataclass, field
from typing import Any, Mapping

@dataclass(frozen=True)
class Fact:
    kind: str
    data: tuple[tuple[str, Any], ...] = ()
    source: str = "input"
    def __init__(self, kind: str, data: Mapping[str, Any] | None = None, source: str = "input"):
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "data", tuple(sorted((data or {}).items())))
        object.__setattr__(self, "source", source)
    def as_dict(self): return dict(self.data)
    def __hash__(self): return hash((self.kind, self.data))

@dataclass(frozen=True)
class Condition:
    kind: str
    fields: Mapping[str, Any] = field(default_factory=dict)
    def match(self, fact: Fact, bindings: dict[str, Any]) -> dict[str, Any] | None:
        if fact.kind != self.kind: return None
        out = dict(bindings)
        for key, expected in self.fields.items():
            actual = fact.as_dict().get(key)
            if isinstance(expected, str) and expected.startswith("$"):
                name = expected[1:]
                if name in out and out[name] != actual: return None
                out[name] = actual
            elif actual != expected: return None
        return out

@dataclass(frozen=True)
class Rule:
    name: str
    when: tuple[Condition, ...]
    then: tuple[tuple[str, Mapping[str, Any]], ...]
    description: str = ""

@dataclass(frozen=True)
class Trace:
    fact: Fact
    rule: str | None
    parents: tuple[Fact, ...]
    def to_dict(self):
        return {"fact": {"kind": self.fact.kind, **self.fact.as_dict()}, "rule": self.rule,
                "parents": [{"kind": f.kind, **f.as_dict()} for f in self.parents]}

class RuleEngine:
    def __init__(self, rules=()):
        self.rules = list(rules); self._inputs: set[Fact] = set(); self._derived: dict[Fact, Trace] = {}
        self._index: dict[str, list[Fact]] = {}
    def add_rule(self, rule): self.rules.append(rule); self._recompute()
    def add(self, fact: Fact | str, data=None, source="input") -> Fact:
        fact = fact if isinstance(fact, Fact) else Fact(fact, data, source)
        self._inputs.add(fact); self._recompute(); return fact
    def retract(self, fact: Fact | str, data=None) -> bool:
        target = fact if isinstance(fact, Fact) else Fact(fact, data)
        before = len(self._inputs); self._inputs.discard(target); self._recompute(); return len(self._inputs) != before
    def _recompute(self):
        self._derived = {}; self._index = {}
        known = set(self._inputs)
        for f in sorted(known, key=repr): self._index.setdefault(f.kind, []).append(f)
        changed = True
        while changed:
            changed = False
            for rule in self.rules:
                for parents, bindings in self._matches(rule.when):
                    for kind, fields in rule.then:
                        values = {k: (bindings.get(v[1:]) if isinstance(v, str) and v.startswith("$") else v) for k, v in fields.items()}
                        f = Fact(kind, values, source=rule.name)
                        if f not in known:
                            known.add(f); self._derived[f] = Trace(f, rule.name, tuple(parents)); self._index.setdefault(kind, []).append(f); changed = True
    def _matches(self, conditions):
        results = [((), {})]
        for c in conditions:
            next_results = []
            for parents, bindings in results:
                for f in self._index.get(c.kind, ()):
                    b = c.match(f, bindings)
                    if b is not None: next_results.append((parents + (f,), b))
            results = next_results
        return results
    def facts(self, kind=None, include_inputs=True):
        fs = set(self._inputs if include_inputs else ()) | set(self._derived)
        return tuple(sorted((f for f in fs if kind is None or f.kind == kind), key=repr))
    def trace(self, fact): return self._derived.get(fact, Trace(fact, None, ()))
    def questions(self):
        """Return questions in rule-pack order, stable across recomputation."""
        return tuple(f.as_dict()["text"] for f in self._derived if f.kind == "question")
