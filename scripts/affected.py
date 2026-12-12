"""What a change affects, for the gate (scripts/gate.sh).

Reads the files changed since HEAD (tracked, staged and untracked
alike; GATE_BASE names another base, such as origin/main) and prints
one line per thing the gate should test:

  demo SLUG    a demo whose own files changed, or that imports a changed
               library (u_se< "Name"), or every demo when the shared page
               shell, the tooling or a pin changed: its CLI baselines,
               cargo test, the wasm32 check and its page in the browser
  lib NAME     a library whose own files changed, or that imports a
               changed one: its baselines, pinned types and expansions,
               its doc examples
  shells       the shared page shells (shared/microscope, shared/lesson):
               their tests, when a library's source changed, since both
               embed every library and run it (in the fast plan too:
               they take seconds)
  pages        the libraries' site (site/) and the pages of the demos
               above are built; the libs site runs in the browser
  timeline     the ML timeline (timeline/, and a demo's demo.toml or
               screenshot.png, which it builds in): its tests, its page
               built and checked in the browser
  all          everything (the full gate): the shared shell, scripts,
               the justfile, a pin, the templates or this planner changed

The cheap checks (the tooling self-tests, spelling, asks, rebind,
literal c_at chains, markdown) always run; a change to the docs alone
plans nothing else.

The fast plan (--fast, for `just gate` before a commit) is what can be
checked in about two minutes: the demos and libraries whose own files
changed (a demo's command-line baselines only, a library's baselines
and doc examples), "shells" when a library's source changed, and "rust DIR" for each directory holding a changed
Rust workspace (its build and clippy, never deferred). What importers,
pages, the browser and the tooling's self-tests would add is left to
`just nightly` (scripts/nightly.sh), which runs the full gate after the
commit; the gate prints what it left.

  scripts/py scripts/affected.py              # the plan for the present change
  scripts/py scripts/affected.py --fast       # the fast plan for it
  scripts/py scripts/affected.py --self-test  # the planner on known changes
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# A change here affects everything.
EVERYTHING = ("shared/", "scripts/", "justfile", "XETAL_COMMIT", "XETAL_LIBRARIES_COMMIT", "templates/", ".python-version")
# Documentation and records: the cheap checks only.
DOCS_ONLY = (".md", ".agentrail/", ".gitignore", "LICENSE", ".github/")


def demos():
    return sorted(p.name for p in (ROOT / "demos").iterdir() if (p / "demo.toml").exists() and p.name != "_template")


def libs():
    return sorted(p.name for p in (ROOT / "libs").iterdir() if (p / "src").is_dir())


def imports(path):
    """The libraries a directory's X_eTaL (and Rust, for a page's programs) names with u_se<."""
    names = set()
    for p in list(path.rglob("*.xtl")) + list(path.rglob("*.xtlm")) + list(path.rglob("*.rs")):
        if "target" in p.parts:
            continue
        try:
            text = p.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        names.update(re.findall(r'u_se<\s*\\?"([A-Z][A-Za-z0-9]*)\\?"', text))
    return names


def changed(base=None):
    base = base or os.environ.get("GATE_BASE", "HEAD")
    out = subprocess.run(["git", "diff", "--name-only", base], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    files = set(out.split())
    out = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    files.update(out.split())
    return sorted(files)


def plan(files, demo_names, lib_names, demo_imports, lib_imports):
    """The plan's lines for the changed files: see the module's doc."""
    files = [f for f in files if not (f.endswith(DOCS_ONLY[0]) or f.startswith(DOCS_ONLY[1:]))]
    if not files:
        return []
    # A stylesheet changes how a page looks, not what its baselines read: the pages are rebuilt.
    styles = [f for f in files if f.endswith(".css")]
    files = [f for f in files if not f.endswith(".css")]
    if any(f.startswith(EVERYTHING) or f == "justfile" for f in files):
        return ["all"]
    if not files:
        return ["pages"] if styles else []
    touched_demos = {f.split("/")[1] for f in files if f.startswith("demos/") and f.count("/") >= 2}
    touched_libs = {f.split("/")[1] for f in files if f.startswith("libs/") and f.count("/") >= 2}
    site = any(f.startswith("site/") for f in files)
    # The timeline also builds in each demo's demo.toml and screenshot.
    timeline = any(f.startswith("timeline/") or (f.startswith("demos/") and f.endswith(("/demo.toml", "/screenshot.png")))
                   for f in files)
    if any(not (f.startswith(("demos/", "libs/", "site/", "bench/", "timeline/"))) for f in files):
        return ["all"]  # a file the planner does not know
    # A changed library affects what imports it, transitively.
    affected_libs = set(touched_libs)
    while True:
        more = {l for l in lib_names if lib_imports[l] & affected_libs} - affected_libs
        if not more:
            break
        affected_libs |= more
    affected_demos = set(touched_demos) | {d for d in demo_names if demo_imports[d] & affected_libs}
    lines = [f"demo {d}" for d in sorted(affected_demos)] + [f"lib {l}" for l in sorted(affected_libs)]
    if lib_source(files):
        lines.append("shells")
    if affected_demos or affected_libs or site:
        lines.append("pages")
    if timeline:
        lines.append("timeline")
    return lines


RUST = (".rs", "Cargo.toml", "Cargo.lock", "build.rs", "Trunk.toml")


def lib_source(files):
    """Whether a library's source changed: what the page shells embed."""
    return any(f.startswith("libs/") and "/src/" in f for f in files)


def rust_dir(f):
    """The directory whose Cargo workspaces a changed Rust file belongs to: demos/X, shared/X, or a top-level directory."""
    parts = f.split("/")
    if len(parts) < 2 or not f.endswith(RUST):
        return None
    return "/".join(parts[:2]) if parts[0] in ("demos", "shared") and len(parts) > 2 else parts[0]


def fast_plan(files, demo_names, lib_names):
    """The fast plan's lines: see the module's doc."""
    files = [f for f in files if not (f.endswith(DOCS_ONLY[0]) or f.startswith(DOCS_ONLY[1:]))]
    touched_demos = sorted({f.split("/")[1] for f in files if f.startswith("demos/") and f.count("/") >= 2} & set(demo_names))
    touched_libs = sorted({f.split("/")[1] for f in files if f.startswith("libs/") and f.count("/") >= 2} & set(lib_names))
    rust = sorted({d for d in map(rust_dir, files) if d})
    shells = ["shells"] if lib_source(files) else []
    return [f"demo {d}" for d in touched_demos] + [f"lib {l}" for l in touched_libs] + shells + [f"rust {r}" for r in rust]


def present():
    demo_names, lib_names = demos(), libs()
    demo_imports = {d: imports(ROOT / "demos" / d) for d in demo_names}
    lib_imports = {l: imports(ROOT / "libs" / l) for l in lib_names}
    return plan(changed(), demo_names, lib_names, demo_imports, lib_imports)


def self_test():
    demo_names = ["cnn-digits", "net-macro", "diffusion"]
    lib_names = ["NN", "Net", "Conv", "Flow"]
    demo_imports = {"cnn-digits": {"NN", "Conv"}, "net-macro": {"NN", "Net"}, "diffusion": {"NN", "Conv"}}
    lib_imports = {"NN": set(), "Net": {"NN"}, "Conv": set(), "Flow": {"Strings"}}
    cases = [
        ([], []),
        (["README.md", "docs/plan.md", "CHANGES.md"], []),
        (["demos/diffusion/diffusion.xtl"], ["demo diffusion", "pages"]),
        (["libs/Flow/src/Flow.xtlm", "libs/Flow/docs/README.md"], ["lib Flow", "shells", "pages"]),
        (["libs/Flow/tests/run.xtl"], ["lib Flow", "pages"]),  # the shells embed src/ only
        (["libs/Conv/src/Conv.xtl"], ["demo cnn-digits", "demo diffusion", "lib Conv", "shells", "pages"]),
        (["libs/NN/src/NN.xtl"], ["demo cnn-digits", "demo diffusion", "demo net-macro", "lib NN", "lib Net", "shells", "pages"]),
        (["site/src/lib.rs"], ["pages"]),
        (["shared/microscope/src/run.rs"], ["all"]),
        (["shared/microscope/microscope.css", "site/style.css"], ["pages"]),
        (["XETAL_COMMIT"], ["all"]),
        (["scripts/gate.sh"], ["all"]),
        (["bench/dense.xtl"], []),  # the timings are not in the gate
        (["timeline/data/timeline.json"], ["timeline"]),
        (["demos/k-means/screenshot.png"], ["demo k-means", "pages", "timeline"]),
        (["timeline/crates/ml-timeline-web/index.html", "demos/diffusion/diffusion.xtl"], ["demo diffusion", "pages", "timeline"]),
    ]
    for files, want in cases:
        got = plan(files, demo_names, lib_names, demo_imports, lib_imports)
        if got != want:
            sys.exit(f"affected: self-test failed for {files}: planned {got}, expected {want}")
    fast_cases = [
        (["README.md", "docs/plan.md"], []),
        (["libs/NN/src/NN.xtl"], ["lib NN", "shells"]),  # its importers wait for the nightly run; the shells do not
        (["libs/Net/tests/sgd.xtl"], ["lib Net"]),
        (["demos/diffusion/diffusion.xtl", "demos/diffusion/web/src/app.rs"], ["demo diffusion", "rust demos/diffusion"]),
        (["shared/microscope/src/run.rs", "scripts/gate.sh"], ["rust shared/microscope"]),
        (["site/Cargo.toml", "timeline/crates/ml-timeline-web/src/lib.rs"], ["rust site", "rust timeline"]),
        (["demos/diffusion/README.md"], []),
    ]
    for files, want in fast_cases:
        got = fast_plan(files, demo_names, lib_names)
        if got != want:
            sys.exit(f"affected: fast self-test failed for {files}: planned {got}, expected {want}")
    print("affected: self-test ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif sys.argv[1:] == ["--fast"]:
        print("\n".join(fast_plan(changed(), demos(), libs())))
    elif sys.argv[1:]:
        sys.exit("usage: scripts/py scripts/affected.py [--self-test | --fast]")
    else:
        print("\n".join(present()))
