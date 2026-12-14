"""Where data/ lives. A git worktree has no data/ (gitignored), so fall back to the main checkout it was made from."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def data_root():
    """The repo root whose data/ holds the nets and generated files: $RETINA_PLANNER_DATA_ROOT, else this checkout
    if it has data/net, else the main checkout of this worktree."""
    env = os.environ.get("RETINA_PLANNER_DATA_ROOT")
    if env:
        return Path(env)
    git = ROOT / ".git"
    if not (ROOT / "data/net").exists() and git.is_file():  # "gitdir: <main>/.git/worktrees/<name>"
        main = Path(git.read_text().split(":", 1)[1].strip()).parents[2]
        if (main / "data").exists():
            return main
    return ROOT
