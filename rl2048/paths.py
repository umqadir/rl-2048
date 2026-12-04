"""Machine-independent path recording for the artifacts the pipeline writes.

Every result JSON records which inputs produced it. Writing those inputs as absolute
paths makes the JSON depend on where the repository and the run directories happen to
live, so the same pipeline run on two machines produces files that differ only in the
recorded paths. `record` converts a path to a form that is identical everywhere:
relative to the run directory when a base is given (so a checkpoint is recorded as
`td_seed1/ckpt_000050000384.pt`), otherwise relative to the repository root (so an
input artifact is recorded as `results/agents_eval.json`). A path under neither root
falls back to its last two components, which still identifies a checkpoint by run and
env step.

Separators are normalized to forward slashes so the recorded value does not depend on
the operating system either.

REPO_ROOT is derived from this file's location, which is correct for both documented
installations (`uv sync` and `pip install -e`) because both leave the package in the
working tree. It is wrong for a copy installed elsewhere, so the pipeline scripts pass
their own `root`, computed from the script's own location, rather than relying on it.
"""

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _relative_to(path, root):
    """`path` relative to `root`, or None if it does not lie inside `root`."""
    try:
        rel = os.path.relpath(path, root)
    except ValueError:  # different drives on Windows
        return None
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        return None
    return rel.replace(os.sep, "/")


def record(path, base=None, root=None):
    """The form of `path` to record in a result file.

    `base` is the directory the path should be reported against when it lies inside one,
    typically the run directory that holds the checkpoints. `root` is the repository root,
    tried next; it defaults to REPO_ROOT and callers that know their own location should
    pass it. A path under neither falls back to its last two components.
    """
    absolute = os.path.abspath(os.path.expanduser(str(path)))
    roots = [base] if base else []
    roots.append(root or REPO_ROOT)
    for candidate in roots:
        rel = _relative_to(absolute, os.path.abspath(os.path.expanduser(str(candidate))))
        if rel is not None:
            return rel
    parent, name = os.path.split(absolute)
    return f"{os.path.basename(parent)}/{name}" if os.path.basename(parent) else name
