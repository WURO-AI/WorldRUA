#!/usr/bin/env python3
"""Structure check of the rsr package against its layers (tools/structure_map.py, docs/ARCHITECTURE.md).

It reads source text only: every file is parsed with ast and nothing of the package is imported or run.

  python tools/check_structure.py                    summary
  python tools/check_structure.py --list private     one finding per line; kinds: imports private vocab unknown
                                                      broken compat dict skills map moves
  python tools/check_structure.py --json out.json    the full result
  python tools/check_structure.py --against earlier.json    exit 1 if any gated count went up since that result
                                                      (a file written by --json)
  python tools/check_structure.py --repo /path/to/another/repo               that checkout, with its own map
  python tools/check_structure.py --strict                                   exit 1 unless every rule holds

What it counts
  imports   rule 1: code of one module using another module it may not import (ALLOWED). The optional ownership
            maps HOMES and TOP_HOMES determine which module a function belongs to.
  file_imports  the same rule read by files only: an import statement whose file may not import the file it loads.
  cycles    files of rsr/ that import each other in a circle (function-level imports count).
  private   rule 2: an underscore member reached from another module than the one it belongs to.
  vocab     rule 3: words naming a particular operation or object, in identifiers and strings of the skeleton.
  compat    rule 4: names other code relies on (ablation, runner, agent programs) that are missing.
  skills    one skill importing another without the pair being registered in SKILL_LINKS.
  unknown   an attribute of Ctx, Harness, ... that is defined nowhere.
  broken    an import inside rsr that finds no module or no such name.
  dict      state kept by writing into an object's __dict__.
  misplaced lines of code that sit in a file of another module than the one they belong to.
"""
import argparse
import ast
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# --repo PATH: check another checkout with this script and that checkout's own tools/structure_map.py
REPO = os.path.abspath(sys.argv[sys.argv.index("--repo") + 1]) if "--repo" in sys.argv else os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "tools"))
import structure_map as SM  # noqa: E402  (data only)

PKG = "rsr"
GATED = ["imports", "file_imports", "cycles", "private", "vocab", "compat", "skills", "unknown", "broken", "dict",
         "misplaced", "map"]
VOCAB = set(SM.VOCAB)
ALLOWED_TEXT = set(getattr(SM, "VOCAB_ALLOW_TEXT", {}))
FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)


# ------------------------------------------------------------------------------------------------------ the tree
def py_files(top):
    out = []
    base = os.path.join(REPO, top)
    for dp, dn, fn in os.walk(base):
        dn[:] = sorted(d for d in dn if d != "__pycache__" and not d.startswith("."))
        for f in sorted(fn):
            if f.endswith(".py"):
                out.append(os.path.relpath(os.path.join(dp, f), REPO).replace(os.sep, "/"))
    return out


def module_of_file(rel):
    if not rel.startswith(PKG + "/"):
        return "outside"
    inner = rel[len(PKG) + 1:]
    for prefix, mod in SM.LAYOUT:
        if inner == prefix or (prefix.endswith("/") and inner.startswith(prefix)):
            return mod
    return SM.FRONT


def target_names(t):
    if isinstance(t, ast.Name):
        return [t.id]
    if isinstance(t, (ast.Tuple, ast.List)):
        return [n for e in t.elts for n in target_names(e)]
    if isinstance(t, ast.Starred):
        return target_names(t.value)
    return []


def top_names(tree):
    """Names bound at the top level of a module (also inside its top-level if/try/with/for)."""
    names, star = set(), False

    def walk(stmts):
        nonlocal star
        for s in stmts:
            if isinstance(s, FUNCS + (ast.ClassDef,)):
                names.add(s.name)
            elif isinstance(s, ast.Assign):
                for t in s.targets:
                    names.update(target_names(t))
            elif isinstance(s, (ast.AnnAssign, ast.AugAssign)):
                names.update(target_names(s.target))
            elif isinstance(s, ast.Import):
                for a in s.names:
                    names.add((a.asname or a.name).split(".")[0])
            elif isinstance(s, ast.ImportFrom):
                for a in s.names:
                    if a.name == "*":
                        star = True
                    else:
                        names.add(a.asname or a.name)
            elif isinstance(s, ast.If):
                walk(s.body)
                walk(s.orelse)
            elif isinstance(s, ast.Try):
                walk(s.body)
                for h in s.handlers:
                    walk(h.body)
                walk(s.orelse)
                walk(s.finalbody)
            elif isinstance(s, (ast.With, ast.For, ast.While)):
                walk(s.body)
                walk(getattr(s, "orelse", []))

    walk(tree.body)
    return names, star


class FileInfo(object):
    def __init__(self, rel):
        self.rel = rel
        with open(os.path.join(REPO, rel), encoding="utf-8") as f:
            self.src = f.read()
        self.tree = ast.parse(self.src, rel)
        self.lines = len(self.src.splitlines())
        self.module = module_of_file(rel)
        self.top, self.star = top_names(self.tree)
        self.docs = set()
        for n in ast.walk(self.tree):
            if isinstance(n, FUNCS + (ast.ClassDef, ast.Module)) and n.body and isinstance(n.body[0], ast.Expr) \
                    and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
                self.docs.add(id(n.body[0].value))


class ClassInfo(object):
    def __init__(self, fi, node):
        self.file, self.name, self.node = fi.rel, node.name, node
        self.bases = [b.id if isinstance(b, ast.Name) else b.attr for b in node.bases
                      if isinstance(b, (ast.Name, ast.Attribute))]
        self.methods = {m.name for m in node.body if isinstance(m, FUNCS)}
        self.level = set()
        for m in node.body:
            if isinstance(m, ast.Assign):
                for t in m.targets:
                    self.level.update(target_names(t))
            elif isinstance(m, (ast.AnnAssign, ast.AugAssign)):
                self.level.update(target_names(m.target))
        self.attrs = {x.attr for x in ast.walk(node) if isinstance(x, ast.Attribute)
                      and isinstance(x.value, ast.Name) and x.value.id == "self" and isinstance(x.ctx, ast.Store)}

    def own(self):
        return self.methods | self.level | self.attrs


FILES = {}       # every parsed file
CLASSES = {}     # classes of rsr/ by name
EXTERNAL = collections.defaultdict(set)    # class -> attributes some other code assigns on its objects


def file_of_module(parts):
    base = "/".join(parts)
    if base + ".py" in FILES:
        return base + ".py"
    if base + "/__init__.py" in FILES:
        return base + "/__init__.py"
    return None


def package_parts(rel):
    return rel[:-3].split("/")[:-1]


def top_home(rel, name):
    for home, names in SM.TOP_HOMES.get(rel, {}).items():
        if name in names:
            return home
    return module_of_file(rel)


def class_home(cls):
    return top_home(CLASSES[cls].file, cls)


def member_home(cls, name):
    for home, names in SM.HOMES.get(cls, {}).items():
        if name in names:
            return home
    return class_home(cls)


def all_members(cls, seen=()):
    if cls not in CLASSES or cls in seen:
        return set()
    out = CLASSES[cls].own() | set(SM.DYNAMIC.get(cls, ())) | EXTERNAL[cls]
    for b in CLASSES[cls].bases:
        out |= all_members(b, seen + (cls,))
    return out


def is_private(name):
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def words(text, identifier):
    if identifier:
        out = []
        for chunk in re.split(r"[^A-Za-z]+", text):
            out += re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", chunk)
        return [w.lower() for w in out]
    return [w.lower() for w in re.findall(r"[A-Za-z]+", text)]


# ------------------------------------------------------------------------------------------------------ imports
def resolve(rel, node):
    """An import statement -> [(bound name, file it binds or None, name in that file or None, file loaded, problem)].
    A file of None means outside the package."""
    out = []
    if isinstance(node, ast.Import):
        for a in node.names:
            parts = a.name.split(".")
            if parts[0] != PKG:
                out.append((a.asname or parts[0], None, None, None, None))
                continue
            f = file_of_module(parts)
            if f is None:
                out.append((a.asname or parts[0], None, None, None, "no module %s" % a.name))
            else:
                out.append((a.asname or parts[0], f if a.asname else file_of_module([PKG]), None, f, None))
        return out
    if node.level == 0:
        parts = (node.module or "").split(".")
        if parts[0] != PKG:
            return [(a.asname or a.name, None, None, None, None) for a in node.names]
    else:
        base = package_parts(rel)
        up = node.level - 1
        if up > len(base):
            return [(a.asname or a.name, None, None, None, "relative import above the package") for a in node.names]
        parts = (base[:len(base) - up] if up else base) + (node.module.split(".") if node.module else [])
        if not parts or parts[0] != PKG:
            return [(a.asname or a.name, None, None, None, None) for a in node.names]
    for a in node.names:
        sub = file_of_module(parts + [a.name])
        if sub is not None:
            out.append((a.asname or a.name, sub, None, sub, None))
            continue
        f = file_of_module(parts)
        if f is None:
            out.append((a.asname or a.name, None, None, None, "no module %s" % ".".join(parts)))
            continue
        problem = None
        if a.name != "*" and a.name not in FILES[f].top and not FILES[f].star:
            problem = "%s has no top-level name %s" % (f, a.name)
        out.append((a.asname or a.name, f, a.name, f, problem))
    return out


def import_aliases(rel, nodes):
    out = {}
    for n in nodes:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for alias, f, name, _, _ in resolve(rel, n):
                out[alias] = (f, name)
    return out


# ------------------------------------------------------------------------------------------------------- scopes
class Scope(object):
    __slots__ = ("fi", "cls", "qual", "home", "aliases", "types", "shadow")

    def __init__(self, fi, cls, qual, home, aliases, types, shadow):
        self.fi, self.cls, self.qual, self.home = fi, cls, qual, home
        self.aliases, self.types, self.shadow = aliases, types, shadow


def function_locals(fn):
    names = set()
    a = fn.args
    for x in list(getattr(a, "posonlyargs", [])) + list(a.args) + list(a.kwonlyargs):
        names.add(x.arg)
    for x in (a.vararg, a.kwarg):
        if x is not None:
            names.add(x.arg)
    body = fn.body if isinstance(fn.body, list) else [fn.body]
    for stmt in body:
        for n in ast.walk(stmt):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                names.add(n.id)
            elif isinstance(n, FUNCS + (ast.ClassDef,)):
                names.add(n.name)
    return names


def expr_class(node, sc):
    """The class of the object an expression denotes, when the code or the conventions say."""
    if isinstance(node, ast.Name):
        if node.id == "self" and sc.cls:
            return sc.cls
        if node.id in sc.types:
            return sc.types[node.id]
        if node.id in sc.aliases:
            return None
        return SM.RECEIVERS.get(node.id)
    if isinstance(node, ast.Attribute):
        k = expr_class(node.value, sc)
        return SM.ATTR_CLASS.get((k, node.attr)) if k else None
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute):
        k = expr_class(node.value.value, sc)
        return SM.ITEM_CLASS.get((k, node.value.attr)) if k else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in CLASSES:
        return node.func.id
    return None


def infer_types(fn, sc):
    """Local names whose class an assignment shows; a name assigned something unknown stops following a convention."""
    body = fn.body if isinstance(fn.body, list) else [fn.body]
    assigns = sorted((n for stmt in body for n in ast.walk(stmt) if isinstance(n, ast.Assign)),
                     key=lambda n: (n.lineno, n.col_offset))
    types = dict(sc.types)
    probe = Scope(sc.fi, sc.cls, sc.qual, sc.home, sc.aliases, types, sc.shadow)
    found = collections.defaultdict(set)

    def note(name, klass):
        found[name].add(klass)
        known = found[name] - {None}
        types[name] = next(iter(known)) if len(known) == 1 else None    # one class among its assignments, or unknown

    for _ in range(2):
        for a in assigns:
            for t in a.targets:
                if isinstance(t, ast.Name):
                    note(t.id, expr_class(a.value, probe))
                elif isinstance(t, (ast.Tuple, ast.List)):
                    if isinstance(a.value, (ast.Tuple, ast.List)) and len(t.elts) == len(a.value.elts):
                        for x, v in zip(t.elts, a.value.elts):
                            if isinstance(x, ast.Name):
                                note(x.id, expr_class(v, probe))
                    else:
                        for name in target_names(t):
                            note(name, None)
    return types


class Scan(object):
    def __init__(self):
        self.edges = []        # uses of another module: src file, line, src home, target home, target file, name, how
        self.private = []
        self.vocab = []
        self.candidates = []   # (class, attribute, file, line): to be checked against the members at the end
        self.dict_state = []
        self.broken = []
        self.stale = []
        self.skills = []
        self.mode_checks = 0

    # -- a file
    def file(self, fi):
        aliases = import_aliases(fi.rel, self.top_imports(fi.tree.body))
        sc = Scope(fi, None, "<module>", fi.module, aliases, {}, set())
        for stmt in fi.tree.body:
            if isinstance(stmt, ast.ClassDef):
                self.klass(stmt, sc)
            elif isinstance(stmt, FUNCS):
                self.function(stmt, Scope(fi, None, stmt.name, top_home(fi.rel, stmt.name), aliases, {}, set()))
            else:
                self.walk(stmt, sc)

    def top_imports(self, stmts):
        out = []
        for s in stmts:
            if isinstance(s, (ast.Import, ast.ImportFrom)):
                out.append(s)
            elif isinstance(s, ast.If):
                out += self.top_imports(s.body) + self.top_imports(s.orelse)
            elif isinstance(s, ast.Try):
                out += self.top_imports(s.body) + self.top_imports(s.orelse) + self.top_imports(s.finalbody)
                for h in s.handlers:
                    out += self.top_imports(h.body)
        return out

    def klass(self, node, sc):
        fi = sc.fi
        own = Scope(fi, node.name, node.name, top_home(fi.rel, node.name), sc.aliases, {}, set())
        self.ident(node.name, node, own)
        for x in node.bases + node.decorator_list:
            self.walk(x, own)
        for item in node.body:
            if isinstance(item, FUNCS):
                home = member_home(node.name, item.name) if node.name in CLASSES else own.home
                self.function(item, Scope(fi, node.name, "%s.%s" % (node.name, item.name), home, sc.aliases, {},
                                          set()))
            else:
                self.walk(item, own)

    def function(self, fn, sc):
        """fn in the scope sc that already carries its class and home."""
        body = fn.body if isinstance(fn.body, list) else [fn.body]
        local = import_aliases(sc.fi.rel, [n for stmt in body for n in ast.walk(stmt)])
        aliases = dict(sc.aliases)
        aliases.update(local)
        shadow = set(sc.shadow) | (function_locals(fn) - set(local))
        inner = Scope(sc.fi, sc.cls, sc.qual, sc.home, aliases, sc.types, shadow)
        inner.types = infer_types(fn, inner)
        if not isinstance(fn, ast.Lambda):
            self.ident(fn.name, fn, inner)
            for x in fn.decorator_list:
                self.walk(x, sc)
        a = fn.args
        for x in list(getattr(a, "posonlyargs", [])) + list(a.args) + list(a.kwonlyargs) + [a.vararg, a.kwarg]:
            if x is not None:
                self.ident(x.arg, x, inner)
        for x in list(a.defaults) + [d for d in a.kw_defaults if d is not None]:
            self.walk(x, sc)
        for stmt in body:
            self.walk(stmt, inner)

    # -- the nodes
    def walk(self, node, sc):
        if isinstance(node, FUNCS + (ast.Lambda,)):
            self.function(node, sc)
            return
        if isinstance(node, ast.ClassDef):
            self.ident(node.name, node, sc)
            for item in node.body:
                self.walk(item, sc)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            self.import_statement(node, sc)
            return
        if isinstance(node, ast.Attribute):
            if self.attribute(node, sc):
                return
        elif isinstance(node, ast.Name):
            self.name(node, sc)
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, str) and id(node) not in sc.fi.docs:
                self.text(node.value, node, sc)
        elif isinstance(node, ast.keyword):
            if node.arg:
                self.ident(node.arg, node.value, sc)
        elif isinstance(node, ast.Compare):
            if any(isinstance(x, ast.Attribute) and x.attr == "mode" for x in [node.left] + node.comparators):
                self.mode_checks += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in ("getattr", "hasattr", "setattr") and len(node.args) >= 2 \
                and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
            # an attribute named by a string is an attribute all the same: a rename must not leave it behind
            k, name = expr_class(node.args[0], sc), node.args[1].value
            if k in CLASSES and k in SM.CHECKED and not name.startswith("__"):
                if node.func.id == "setattr":
                    EXTERNAL[k].add(name)
                else:
                    self.candidates.append((k, name, self.where(node, sc)))
                if is_private(name) and not (isinstance(node.args[0], ast.Name) and node.args[0].id in ("self", "cls")):
                    self.private_use(node, sc, k, name, "by-string")
        for child in ast.iter_child_nodes(node):
            self.walk(child, sc)

    def where(self, node, sc):
        return {"file": sc.fi.rel, "line": getattr(node, "lineno", 0), "in": sc.qual, "home": sc.home}

    def ident(self, text, node, sc):
        if sc.home in SM.SKELETON and text not in ALLOWED_TEXT:
            for w in words(text, True):
                if w in VOCAB and (sc.home, w) not in SM.VOCAB_ALLOW:
                    self.vocab.append(dict(self.where(node, sc), word=w, text=text, kind="identifier"))

    def text(self, value, node, sc):
        if sc.home in SM.SKELETON and value[:60] not in ALLOWED_TEXT:
            for w in sorted(set(words(value, False))):
                if w in VOCAB and (sc.home, w) not in SM.VOCAB_ALLOW:
                    self.vocab.append(dict(self.where(node, sc), word=w, text=value[:60], kind="string"))

    def use(self, node, sc, tgt_file, tgt_name, how):
        tgt_home = top_home(tgt_file, tgt_name) if tgt_name else module_of_file(tgt_file)
        self.edges.append(dict(self.where(node, sc), target_home=tgt_home, target_file=tgt_file, name=tgt_name,
                               how=how))
        return tgt_home

    def import_statement(self, node, sc):
        rel = sc.fi.rel
        for alias, f, name, loaded, problem in resolve(rel, node):
            if problem:
                item = dict(self.where(node, sc), problem=problem)
                (self.stale if rel.startswith("tools/test_") else self.broken).append(item)
            if loaded is None:
                continue
            tgt_home = self.use(node, sc, loaded, name, "import")
            if name and is_private(name) and tgt_home != sc.home:
                self.private.append(dict(self.where(node, sc), owner=tgt_home, cls=loaded, attr=name, kind="import"))
            a, b = rel[len(PKG) + 1:], loaded[len(PKG) + 1:]
            if a != b and all(x.startswith("skills/") and x.count("/") == 1 and not x.endswith("__init__.py")
                              for x in (a, b)) and (a, b) not in SM.SKILL_LINKS:
                self.skills.append(dict(self.where(node, sc), target=loaded))

    def name(self, node, sc):
        self.ident(node.id, node, sc)
        if not isinstance(node.ctx, ast.Load) or node.id in sc.shadow:
            return
        if node.id in sc.aliases:
            f, name = sc.aliases[node.id]
            if f is not None:
                self.use(node, sc, f, name, "use")
        elif node.id in sc.fi.top and sc.qual != "<module>":
            if top_home(sc.fi.rel, node.id) != sc.home:
                self.use(node, sc, sc.fi.rel, node.id, "use")

    def attribute(self, node, sc):
        """True when the node was dealt with whole (a name of an imported module)."""
        attr, recv = node.attr, node.value
        self.ident(attr, node, sc)
        if isinstance(recv, ast.Name) and recv.id in sc.aliases and recv.id not in sc.shadow \
                and sc.aliases[recv.id][0] is not None and sc.aliases[recv.id][1] is None:
            f = sc.aliases[recv.id][0]
            self.ident(recv.id, recv, sc)
            if f.endswith("__init__.py") and file_of_module(f[:-len("/__init__.py")].split("/") + [attr]):
                f, name = file_of_module(f[:-len("/__init__.py")].split("/") + [attr]), None
            else:
                name = attr
                if attr not in FILES[f].top and not FILES[f].star and not attr.startswith("__"):
                    item = dict(self.where(node, sc), problem="%s has no top-level name %s" % (f, attr))
                    (self.stale if sc.fi.rel.startswith("tools/test_") else self.broken).append(item)
            owner = self.use(node, sc, f, name, "use")
            if name and is_private(name) and owner != sc.home:
                self.private.append(dict(self.where(node, sc), owner=owner, cls=f, attr=name, kind="module"))
            return True
        k = expr_class(recv, sc)
        if attr == "__dict__":
            self.dict_state.append(dict(self.where(node, sc), cls=k or "?"))
            return False
        on_self = isinstance(recv, ast.Name) and recv.id in ("self", "cls")
        if k in CLASSES:
            if isinstance(node.ctx, ast.Store) and not on_self:
                EXTERNAL[k].add(attr)
            if k in SM.CHECKED and not attr.startswith("__"):
                self.candidates.append((k, attr, self.where(node, sc)))
            if is_private(attr):
                self.private_use(node, sc, k, attr, "self" if on_self else "object")
        elif is_private(attr) and not on_self:
            owners = sorted({member_home(c, attr) for c in CLASSES if attr in CLASSES[c].own()})
            if owners and sc.home not in owners:
                self.private.append(dict(self.where(node, sc), owner="|".join(owners), cls="?", attr=attr,
                                         kind="by-name"))
        return False

    def private_use(self, node, sc, cls, attr, kind):
        owner_cls = cls
        if attr not in CLASSES[cls].own() and attr not in SM.DYNAMIC.get(cls, ()):
            for b in CLASSES[cls].bases:           # a member of a base class belongs where the base keeps it
                if b in CLASSES and attr in all_members(b):
                    owner_cls = b
                    break
        owner = member_home(owner_cls, attr)
        if owner != sc.home:
            self.private.append(dict(self.where(node, sc), owner=owner, cls=cls, attr=attr, kind=kind))


# -------------------------------------------------------------------------------------------------------- checks
def allowed(src, tgt):
    return src == "outside" or src == tgt or tgt in SM.ALLOWED.get(src, ())


def circles(graph):
    """Strongly connected components with more than one file (Tarjan)."""
    index, low, stack, on, out, counter = {}, {}, [], set(), [], [0]

    def visit(v):
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on.add(v)
        for w in sorted(graph.get(v, ())):
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = []
            while True:
                w = stack.pop()
                on.discard(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                out.append(sorted(comp))

    for v in sorted(graph):
        if v not in index:
            visit(v)
    return sorted(out)


def line_homes(fi):
    acc, moves, covered = collections.Counter(), [], 0

    def span(n):
        first = min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])])
        return n.end_lineno - first + 1

    for node in fi.tree.body:
        if isinstance(node, FUNCS):
            home = top_home(fi.rel, node.name)
            acc[home] += span(node)
            covered += span(node)
            if home != fi.module:
                moves.append((fi.rel, node.name, span(node), home))
        elif isinstance(node, ast.ClassDef):
            total, inner = span(node), 0
            covered += total
            chome = top_home(fi.rel, node.name)
            for item in node.body:
                if isinstance(item, FUNCS):
                    home = member_home(node.name, item.name) if node.name in CLASSES else chome
                    acc[home] += span(item)
                    inner += span(item)
                    if home != fi.module:
                        moves.append((fi.rel, "%s.%s" % (node.name, item.name), span(item), home))
            acc[chome] += total - inner
            if chome != fi.module:
                moves.append((fi.rel, "%s (class body)" % node.name, total - inner, chome))
    acc[fi.module] += fi.lines - covered
    return acc, moves


def check_map():
    out = []
    for rel, homes in SM.TOP_HOMES.items():
        if rel not in FILES:
            out.append("TOP_HOMES: no file %s" % rel)
            continue
        for home, names in homes.items():
            for name in names:
                if name not in FILES[rel].top:
                    out.append("TOP_HOMES: %s has no top-level name %s" % (rel, name))
    for cls, homes in SM.HOMES.items():
        if cls not in CLASSES:
            out.append("HOMES: no class %s" % cls)
            continue
        members = all_members(cls)
        seen = {}
        for home, names in homes.items():
            if home not in SM.ALLOWED:
                out.append("HOMES: %s names an unknown module %s" % (cls, home))
            for name in names:
                if name not in members:
                    out.append("HOMES: %s has no member %s" % (cls, name))
                if name in seen:
                    out.append("HOMES: %s.%s is listed under %s and %s" % (cls, name, seen[name], home))
                seen[name] = home
    for prefix, mod in SM.LAYOUT:
        if mod not in SM.ALLOWED:
            out.append("LAYOUT: unknown module %s" % mod)
    return out


def check_compat():
    out = []
    for rel, names in SM.COMPAT_NAMES.items():
        if rel not in FILES:
            out.append("%s is missing" % rel)
            continue
        for name in names:
            if name not in FILES[rel].top:
                out.append("%s no longer has %s" % (rel, name))
    for group in (SM.COMPAT_MEMBERS, SM.AGENT_API):
        for cls, names in group.items():
            if cls not in CLASSES:
                out.append("class %s is missing" % cls)
                continue
            members = all_members(cls)
            for name in names:
                if name not in members:
                    out.append("%s no longer has %s" % (cls, name))
    rel, cls, func = SM.NAMESPACE_AT
    keys = set()
    if rel in FILES:
        for n in ast.walk(FILES[rel].tree):
            if isinstance(n, ast.ClassDef) and n.name == cls or (cls is None and isinstance(n, ast.Module)):
                for m in ast.walk(n):
                    if isinstance(m, FUNCS) and m.name == func:
                        keys |= {k.value for d in ast.walk(m) if isinstance(d, ast.Dict) for k in d.keys
                                 if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    for key in SM.NAMESPACE_KEYS:
        if key not in keys:
            out.append("the program namespace (%s %s.%s) no longer has %s" % (rel, cls, func, key))
    return out


def run():
    for rel in py_files(PKG) + py_files("runner") + py_files("tools"):
        if rel.startswith("tools/") and os.path.basename(rel) in ("check_structure.py", "structure_map.py"):
            continue
        FILES[rel] = FileInfo(rel)
    for rel, fi in FILES.items():
        if rel.startswith(PKG + "/"):
            for node in fi.tree.body:
                if isinstance(node, ast.ClassDef):
                    CLASSES[node.name] = ClassInfo(fi, node)
    scan = Scan()
    for rel in sorted(FILES):
        scan.file(FILES[rel])

    inside = lambda x: x["file"].startswith(PKG + "/")      # the rules are about the package, not about tools/
    bad_edges = [e for e in scan.edges if inside(e) and not allowed(e["home"], e["target_home"])]
    edge_keys = sorted({(e["file"], e["home"], e["target_file"], e["target_home"]) for e in bad_edges})
    statements = [e for e in scan.edges if e["how"] == "import" and inside(e) and e["target_file"] != e["file"]]
    file_bad = [e for e in statements if not allowed(module_of_file(e["file"]), module_of_file(e["target_file"]))]
    file_keys = sorted({(e["file"], e["target_file"]) for e in file_bad})
    graph = collections.defaultdict(set)
    for e in statements:
        graph[e["file"]].add(e["target_file"])
    rings = circles(graph)
    outside_private = len([p for p in scan.private if not inside(p)])
    scan.private = [p for p in scan.private if inside(p)]
    scan.vocab = [v for v in scan.vocab if inside(v)]
    scan.dict_state = [d for d in scan.dict_state if inside(d)]
    scan.skills = [x for x in scan.skills if inside(x)]
    unknown = [dict(w, cls=k, attr=a) for k, a, w in scan.candidates if a not in all_members(k) and inside(w)]
    by_module, by_home, moves = collections.Counter(), collections.Counter(), []
    for rel, fi in FILES.items():
        if rel.startswith(PKG + "/"):
            by_module[fi.module] += fi.lines
            acc, mv = line_homes(fi)
            by_home.update(acc)
            moves += mv
    misplaced = sum(m[2] for m in moves)
    map_problems = check_map()
    compat = check_compat()
    findings = {
        "imports": bad_edges, "file_imports": file_bad, "cycles": [" <-> ".join(r) for r in rings],
        "private": scan.private, "vocab": scan.vocab, "unknown": unknown,
        "broken": scan.broken, "compat": compat, "dict": scan.dict_state, "skills": scan.skills,
        "map": map_problems, "moves": [dict(file=m[0], what=m[1], lines=m[2], home=m[3]) for m in moves],
        "stale_tests": scan.stale,
    }
    counts = {
        "imports": len(edge_keys), "import_sites": len(bad_edges), "file_imports": len(file_keys),
        "cycles": sum(len(r) for r in rings), "private": len(scan.private), "outside_private": outside_private,
        "vocab": len(scan.vocab), "vocab_names": len({(v["home"], v["text"]) for v in scan.vocab}),
        "compat": len(compat), "skills": len(scan.skills), "unknown": len(unknown), "broken": len(scan.broken),
        "dict": len(scan.dict_state), "misplaced": misplaced, "map": len(map_problems),
        "stale_tests": len(scan.stale), "mode_checks": scan.mode_checks,
    }
    rsr_files = [f for f in FILES if f.startswith(PKG + "/")]
    return {"files": len(rsr_files), "lines": sum(FILES[f].lines for f in rsr_files), "counts": counts,
            "lines_by_module": dict(by_module), "lines_by_home": dict(by_home), "findings": findings,
            "import_edges": [list(k) for k in edge_keys], "file_import_edges": [list(k) for k in file_keys],
            "rings": rings}


# -------------------------------------------------------------------------------------------------------- output
ORDER = ["front", "scene_memory", "skills", "primitives", "runtime", "execution", "motion", "perception", "state",
         "platforms",
         "base"]


def table(counter, keyfmt="%s"):
    return ", ".join("%s %d" % (keyfmt % k, v) for k, v in sorted(counter.items(), key=lambda kv: -kv[1]))


def summary(r):
    c, f = r["counts"], r["findings"]
    print("structure of rsr/: %d files, %d lines" % (r["files"], r["lines"]))
    print("  lines by file module : " + ", ".join("%s %d" % (m, r["lines_by_module"].get(m, 0)) for m in ORDER))
    print("  lines by home        : " + ", ".join("%s %d" % (m, r["lines_by_home"].get(m, 0)) for m in ORDER))
    print("  misplaced lines      : %d  (code in a file of another module than its own)" % c["misplaced"])
    print("rule 1  forbidden module imports   : %d file-to-file edges, %d sites" % (c["imports"], c["import_sites"]))
    pairs = collections.Counter("%s->%s" % (e[1], e[3]) for e in r["import_edges"])
    if pairs:
        print("          by direction: " + table(pairs))
    print("        the same by files only        : %d file-to-file imports" % c["file_imports"])
    for a, b in r["file_import_edges"]:
        print("          %s -> %s" % (a, b))
    print("        files importing in a circle    : %d" % c["cycles"])
    for ring in r["rings"]:
        print("          " + ", ".join(x[len(PKG) + 1:] for x in ring))
    print("rule 2  private members across modules: %d sites  (tools/ reaches %d more, not counted)"
          % (c["private"], c["outside_private"]))
    if f["private"]:
        print("          by direction: " + table(collections.Counter("%s->%s" % (p["home"], p["owner"])
                                                                     for p in f["private"])))
        top = collections.Counter("%s.%s" % (p["cls"] if "/" not in str(p["cls"]) else os.path.basename(p["cls"]),
                                             p["attr"]) for p in f["private"])
        print("          most reached: " + ", ".join("%s %d" % kv for kv in top.most_common(8)))
    print("rule 3  operation words in the skeleton: %d occurrences, %d distinct names or strings"
          % (c["vocab"], c["vocab_names"]))
    if f["vocab"]:
        print("          by module: " + table(collections.Counter(v["home"] for v in f["vocab"])))
        print("          by word  : " + table(collections.Counter(v["word"] for v in f["vocab"])))
    print("rule 4  compat names missing        : %d" % c["compat"])
    print("skill-to-skill imports not registered: %d" % c["skills"])
    print("unknown members                      : %d" % c["unknown"])
    print("broken imports                       : %d   (in tools/test_*.py, not gated: %d)"
          % (c["broken"], c["stale_tests"]))
    print("state kept in __dict__               : %d sites" % c["dict"])
    print("problems in structure_map.py         : %d" % c["map"])
    print("comparisons with .mode (information) : %d" % c["mode_checks"])


def listing(r, kind):
    for x in r["findings"][kind]:
        if isinstance(x, str):
            print(x)
        elif kind == "moves":
            print("%-28s %-40s %5d  -> %s" % (x["file"], x["what"], x["lines"], x["home"]))
        else:
            extra = {k: v for k, v in x.items() if k not in ("file", "line", "in", "home")}
            print("%s:%d  [%s, %s]  %s" % (x["file"], x["line"], x["home"], x["in"],
                                           " ".join("%s=%s" % kv for kv in sorted(extra.items()))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", choices=["imports", "file_imports", "cycles", "private", "vocab", "unknown", "broken",
                                       "compat", "dict", "skills", "map", "moves", "stale_tests"])
    ap.add_argument("--json")
    ap.add_argument("--against")
    ap.add_argument("--repo", help="the checkout to check (default: the one this script is in)")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 unless every rule holds (the only circle allowed is between registered skills)")
    a = ap.parse_args()
    r = run()
    if a.list:
        listing(r, a.list)
    else:
        summary(r)
    if a.json:
        with open(a.json, "w") as out:
            json.dump(r, out, indent=1, sort_keys=True)
            out.write("\n")
    if a.strict:
        mutual = {x for x, y in SM.SKILL_LINKS if (y, x) in SM.SKILL_LINKS}
        ringed = {f[len(PKG) + 1:] for ring in r["rings"] for f in ring}
        bad = [k for k in GATED if k != "cycles" and r["counts"][k]] + (["cycles"] if not ringed <= mutual else [])
        print("strict: " + ("every rule holds" if not bad else "FAILED on " + ", ".join(bad)))
        if bad:
            return 1
    if a.against:
        with open(a.against) as f:
            base = json.load(f)["counts"]
        worse = [k for k in GATED if r["counts"][k] > base.get(k, 0)]
        print("against %s:" % a.against)
        for k in GATED:
            print("  %-10s %6d -> %6d%s" % (k, base.get(k, 0), r["counts"][k], "   WORSE" if k in worse else ""))
        return 1 if worse else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
