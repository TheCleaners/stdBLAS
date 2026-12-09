#!/usr/bin/env python3
"""Generate include/experimental/__p1673_bits/linalg_algorithms.hpp.

The public overloads of the [linalg] algorithms are generated from the
declarations in the C++ working draft, so that their template heads,
constraints and Mandates are the standard's.  Each overload checks its
Mandates with static_assert and forwards to the implementation in
linalg::impl.

Usage:
  tools/generate_algorithms.py path/to/cplusplus-draft/source/numerics.tex > \
    include/experimental/__p1673_bits/linalg_algorithms.hpp

Every Constraints and Mandates clause must match one of the patterns
below; an unknown clause stops the generator, so a change in the draft's
wording cannot be dropped silently.
"""
import re
import sys

# ---------------------------------------------------------------- parsing

def clean(t):
    t = re.sub(r"@\\exposconcept\{([^}]*)\}@", r"\1", t)
    t = re.sub(r"\\exposconcept\{([^}]*)\}", r"\1", t)
    t = re.sub(r"@\\libconcept\{([^}]*)\}@", r"\1", t)
    t = re.sub(r"\\libconcept\{([^}]*)\}", r"\1", t)
    t = re.sub(r"@?\\exposid\{([^}]*)\}@?", r"\1", t)
    t = re.sub(r"\\exposidnc\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\tcode\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", t)
    t = re.sub(r"\\iref\{[^}]*\}", "", t)
    t = re.sub(r"\\ref\{[^}]*\}", "", t)
    t = t.replace("\\&", "&").replace("\\newline", " ").replace("\\-", "")
    t = re.sub(r"\$\[\s*0\s*,\s*x\.rank\(\)\)\$", "[0, x.rank())", t)
    return t

def items(text):
    text = re.sub(r"\\begin\{codeblock\}|\\end\{codeblock\}", " ", text)
    text = re.sub(r"\\(begin|end)\{itemize\}", " ", text)
    out = []
    for p in re.split(r"\\item\b", text):
        p = re.sub(r"\s+", " ", p).strip()
        p = re.sub(r"(;|,)?\s*(and|or)?\s*$", "", p).strip().rstrip(".;").strip()
        if p:
            out.append(p)
    return out

def clauses(descr, kind):
    out = []
    pat = (r"\\" + kind + r"\b(.*?)(?=\\pnum|\\(effects|returns|expects|constraints"
           r"|mandates|remarks|throws)\b|\Z)")
    for m in re.finditer(pat, descr, re.S):
        out += items(m.group(1))
    return out

def lets(descr):
    """'Let T be <codeblock>' definitions used by a Mandates clause."""
    out = {}
    for m in re.finditer(r"Let (\w+) be\s*\\begin\{codeblock\}(.*?)\\end\{codeblock\}", descr, re.S):
        out[m.group(1)] = re.sub(r"\s+", " ", m.group(2)).strip()
    return out

def parse(path):
    t = open(path).read()
    t = t[t.index("\\rSec1[linalg]"):]
    nxt = t.find("\\rSec1[", 1)
    t = clean(t[:nxt] if nxt != -1 else t)
    t = t[t.index("\\rSec2[linalg.algs.blas1]"):]
    secs = re.split(r"(\\rSec[234]\[[^\]]+\])", t)
    result = []
    for i in range(1, len(secs), 2):
        name = secs[i][secs[i].index("[") + 1:-1]
        body = secs[i + 1]
        pre = re.sub(r"\\begin\{itemdecl\}.*?\\end\{itemdescr\}", "", body, flags=re.S)
        sec_c, sec_m = clauses(pre, "constraints"), clauses(pre, "mandates")
        for m in re.finditer(r"\\begin\{itemdecl\}(.*?)\\end\{itemdecl\}\s*"
                             r"\\begin\{itemdescr\}(.*?)\\end\{itemdescr\}", body, re.S):
            decls = [re.sub(r"\s+", " ", d).strip() for d in re.split(r";\s*", m.group(1))]
            c = sec_c + clauses(m.group(2), "constraints")
            md = sec_m + clauses(m.group(2), "mandates")
            for d in decls:
                if d:
                    result.append((name, d, c, md, lets(m.group(2))))
    return result

def split_top(s, sep=","):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur.strip()); cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out

def parse_decl(d):
    assert d.startswith("template<"), d
    depth, i = 0, len("template")
    while True:
        depth += {"<": 1, ">": -1}.get(d[i], 0)
        if depth == 0:
            break
        i += 1
    tparams = []
    for p in split_top(d[len("template<"):i]):
        kind, pname = p.rsplit(" ", 1)
        tparams.append((kind, pname))
    rest = d[i + 1:].strip()
    lp = rest.index("(")
    head, params = rest[:lp].strip(), rest[lp + 1:rest.rindex(")")]
    ret, name = head.rsplit(" ", 1)
    fparams = []
    for p in split_top(params):
        ptype, pname = re.match(r"(.*?)\s*(\w+)$", p).groups()
        fparams.append((ptype.strip(), pname))
    return tparams, ret, name, fparams

# ------------------------------------------------------- clause translation

CONCEPTS = {
    "in-vector": "impl::in_vector", "out-vector": "impl::out_vector",
    "inout-vector": "impl::inout_vector", "in-matrix": "impl::in_matrix",
    "out-matrix": "impl::out_matrix", "inout-matrix": "impl::inout_matrix",
    "possibly-packed-out-matrix": "impl::possibly_packed_out_matrix",
    "in-object": "impl::in_object", "out-object": "impl::out_object",
    "inout-object": "impl::inout_object", "scalar": "impl::scalar",
}

def expr(e):
    """Exposition-only names in a draft expression -> this library's names."""
    e = re.sub(r"\b(abs|conj|real|imag)-if-needed\b", r"impl::\1_if_needed", e)
    e = re.sub(r"\bcompatible-static-extents\b", "impl::compatible_static_extents", e)
    e = re.sub(r"\bpossibly-addable\b", "impl::possibly_addable", e)
    e = re.sub(r"\bpossibly-multipliable\b", "impl::possibly_multipliable", e)
    e = re.sub(r"(?<![\w:])declval<", "std::declval<", e)
    return e

class Unknown(Exception):
    pass

def mandate(clause, tnames, pnames, letdefs):
    """C++ condition for a Mandates clause, or None if it does not apply."""
    m = re.fullmatch(r"(.*) is true for those overloads (?:that take an?|with an?) (\w+) parameter", clause)
    if m:
        return mandate(m.group(1) + " is true", tnames, pnames, letdefs) if m.group(2) in pnames else None
    m = re.fullmatch(r"For all r in the range \[0, x\.rank\(\)\), compatible-static-extents<(\w+), (\w+)>\(r, r\) is true", clause)
    if m:
        return f"impl::compatible_static_extents_all<{m.group(1)}, {m.group(2)}>()"
    m = re.fullmatch(r"((?:compatible-static-extents|possibly-addable|possibly-multipliable)<.*>\(.*\)) is true", clause)
    if m:
        return expr(m.group(1))
    m = re.fullmatch(r"If the function has an? (\w+) template parameter and (?:if )?(\w+) has layout_blas_packed layout, "
                     r"then the layout's Triangle template argument has the same type as the function's Triangle template argument", clause)
    if m:
        if m.group(1) not in tnames:
            return None
        return f"impl::packed_triangle_matches_v<typename {m.group(2)}::layout_type, Triangle>"
    m = re.fullmatch(r"If (\w+) has layout_blas_packed layout, then the layout's Triangle template argument "
                     r"has the same type as the function's Triangle template argument", clause)
    if m:
        if m.group(1) not in tnames:
            raise Unknown(f"{clause!r}: no template parameter {m.group(1)}")
        return f"impl::packed_triangle_matches_v<typename {m.group(1)}::layout_type, Triangle>"
    m = re.fullmatch(r"(\w+)::value_type and Scalar are either a floating-point type, or a specialization of complex\. "
                     r"Let a be (.*) and let init_abs be (.*)\. Then, decltype\(init_abs \* init_abs \+ a \* a\) is convertible to Scalar", clause)
    if m:
        a, ia = expr(m.group(2)), expr(m.group(3))
        return (f"impl::is_floating_point_or_complex_v<typename {m.group(1)}::value_type> && "
                f"impl::is_floating_point_or_complex_v<Scalar> && "
                f"std::is_convertible_v<decltype({ia} * {ia} + {a} * {a}), Scalar>")
    m = re.fullmatch(r"decltype\((.*)\) is convertible to Scalar", clause)
    if m:
        return f"std::is_convertible_v<decltype({expr(m.group(1))}), Scalar>"
    m = re.fullmatch(r"declval<(\w+)>\(\) < declval<\1>\(\) is a valid expression", clause)
    if m:
        t = letdefs.get(m.group(1))
        if t is None:
            raise Unknown(f"{clause!r}: {m.group(1)} is not defined")
        return f"requires {{ std::declval<{expr(t)}>() < std::declval<{expr(t)}>(); }}"
    raise Unknown(clause)

def constraint(clause, ptypes):
    m = re.fullmatch(r"(\w+)\.rank\(\) equals (\w+)\.rank\(\)", clause)
    if m:
        return f"{ptypes[m.group(1)]}::rank() == {ptypes[m.group(2)]}::rank()"
    m = re.fullmatch(r"(\w+)\.rank\(\), (\w+)\.rank\(\), and (\w+)\.rank\(\) are all equal", clause)
    if m:
        a, b, c = (ptypes[g] for g in m.groups())
        return f"{a}::rank() == {b}::rank() && {b}::rank() == {c}::rank()"
    raise Unknown(clause)

# [linalg.algs.reqs]: unconstrained template parameters named ExecutionPolicy,
# Triangle and DiagonalStorage.
NAME_REQS = {
    "ExecutionPolicy": "impl::is_execution_policy_param_v<ExecutionPolicy>",
    "Triangle": "impl::is_triangle_v<Triangle>",
    "DiagonalStorage": "impl::is_diagonal_storage_v<DiagonalStorage>",
    # "any type such that complex<Real> is specified": [complex.numbers.general]
    # specifies complex for the cv-unqualified floating-point types.
    "Real": "std::is_floating_point_v<Real>",
}

def generate(decls):
    out, last_sec, n = [], None, 0
    for sec, d, cons, mands, letdefs in decls:
        tparams, ret, name, fparams = parse_decl(d)
        if name == "setup_givens_rotation":
            continue  # not an mdspan algorithm; defined in blas1_givens.hpp
        tnames = {p for _, p in tparams}
        pnames = {p for _, p in fparams}
        ptypes = {p: t for t, p in fparams}
        head = ", ".join(f"{CONCEPTS.get(k, k)} {p}" for k, p in tparams)
        reqs = [NAME_REQS[p] for k, p in tparams if k == "class" and p in NAME_REQS]
        if "BinaryDivideOp" in tnames:
            # Not in the draft: without it, the in-place solve
            # f(A, t, d, b, divide) and the out-of-place f(A, t, d, b, x)
            # are ambiguous when x is a writable mdspan.
            reqs.append("(! impl::is_mdspan_v<BinaryDivideOp>)")
        reqs += [f"({constraint(c, ptypes)})" for c in cons]
        asserts = []
        for c in mands:
            cond = mandate(c, tnames, pnames, letdefs)
            if cond is not None:
                msg = c.replace("\\", "\\\\").replace('"', '\\"')
                asserts.append(f'  static_assert({cond},\n    "[{sec}] Mandates: {msg}");')
        kinds = {p: k for k, p in tparams}
        def arg(t, p):
            if t == "ExecutionPolicy&&":
                return f"std::forward<ExecutionPolicy>({p})"
            k = kinds.get(t, "")
            if k.startswith(("out-", "inout-", "possibly-packed-out-")):
                return f"impl::output_view({p})"
            return p
        args = ", ".join(arg(t, p) for t, p in fparams)
        params = ", ".join(f"{re.sub(r'(?<![\w:])complex<', 'std::complex<', t)} {p}" for t, p in fparams)
        if sec != last_sec:
            out.append(f"// [{sec}]\n")
            last_sec = sec
        lines = [f"template<{head}>"]
        if reqs:
            lines.append("  requires " + "\n        && ".join(reqs))
        lines.append(f"{ret} {name}({params})")
        lines.append("{")
        lines += asserts
        if "ExecutionPolicy" in tnames:
            lines.append(f"  return impl::call_parallel([&]() -> decltype(auto) {{ return impl::{name}({args}); }});")
        else:
            lines.append(f"  return impl::{name}({args});")
        lines.append("}\n")
        out.append("\n".join(lines) + "\n")
        n += 1
    return "".join(out), n

def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        body, n = generate(parse(sys.argv[1]))
    except Unknown as e:
        sys.exit(f"generate_algorithms.py: no translation for the clause: {e}")
    g = "LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_LINALG_ALGORITHMS_HPP_"
    sys.stdout.write(f"""// Generated by tools/generate_algorithms.py from the [linalg] clause of
// the C++ working draft (source/numerics.tex). Do not edit; regenerate.
//
// The {n} public algorithm overloads, declared as in the draft: the
// exposition-only concepts of [linalg.helpers.concepts], the constraints
// of [linalg.algs.reqs] and each function's Constraints in the requires
// clause, and its Mandates as static_assert. Each forwards to the
// implementation in linalg::impl, passing its output mdspans through
// impl::output_view (element_access.hpp). The overloads with an
// ExecutionPolicy call it through impl::call_parallel, which is noexcept
// ([algorithms.parallel.exceptions]).

#ifndef {g}
#define {g}

#include "linalg_concepts.hpp"
#include "element_access.hpp"

#include <complex>
#include <type_traits>
#include <utility>

namespace stdblas {{
inline namespace __p1673_version_0 {{
namespace linalg {{

{body}}} // end namespace linalg
}} // end inline namespace __p1673_version_0
}} // end namespace stdblas

#endif // {g}
""")

if __name__ == "__main__":
    main()
