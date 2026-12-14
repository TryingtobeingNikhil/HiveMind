"""
A real environment: a directory the agent can read, write and run commands in.

Mocked tools teach you nothing about failure, because mocks only fail the way
you imagined. A filesystem and a shell fail in all the ways real systems do:
missing files, non-zero exits, giant outputs, commands that hang.

Path safety: every path is resolved and must stay under the workspace root
(no ``../../etc/passwd``, no symlink escapes). That's a guard against
*mistakes*, not a security boundary. The shell can still reach anything the
process can. For untrusted tasks run the whole runtime inside a container
(see docker-compose.yml) or swap ``shell`` for a Docker/Firecracker executor.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import signal
from pathlib import Path

from hivemind.tools.base import Effect, Tool, ToolContext, ToolError, tool


class Workspace:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"path '{rel}' escapes the workspace")
        return p

    def write(self, rel: str, content: str) -> None:
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)

    def read(self, rel: str) -> str:
        return self.path(rel).read_text()

    def exists(self, rel: str) -> bool:
        return self.path(rel).exists()

    def reset(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)


def _ws(ctx: ToolContext) -> Workspace:
    return ctx.get("workspace")


@tool
def list_files(ctx: ToolContext, path: str = ".", max_entries: int = 200) -> str:
    """List files under a directory in the workspace (recursive, skips hidden dirs).

    Args:
        path: Directory relative to the workspace root.
        max_entries: Cap on entries returned.
    """
    base = _ws(ctx).path(path)
    if not base.exists():
        raise ToolError(f"'{path}' does not exist")
    root = _ws(ctx).root
    out = []
    for p in sorted(base.rglob("*")):
        if any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(root).parts):
            continue
        rel = p.relative_to(root)
        out.append(f"{rel}/" if p.is_dir() else f"{rel}  ({p.stat().st_size} bytes)")
        if len(out) >= max_entries:
            out.append(f"... (truncated at {max_entries})")
            break
    return "\n".join(out) or "(empty)"


@tool
def read_file(path: str, ctx: ToolContext, start_line: int = 1, max_lines: int = 200) -> str:
    """Read a text file with line numbers. Page through big files with start_line.

    Args:
        path: File path relative to the workspace root.
        start_line: 1-based line to start at.
        max_lines: Max lines to return.
    """
    p = _ws(ctx).path(path)
    if not p.is_file():
        raise ToolError(f"'{path}' is not a file")
    lines = p.read_text(errors="replace").splitlines()
    s = max(1, start_line)
    chunk = lines[s - 1 : s - 1 + max_lines]
    body = "\n".join(f"{i:>5}  {ln}" for i, ln in enumerate(chunk, start=s))
    rest = len(lines) - (s - 1 + len(chunk))
    return body + (f"\n[{rest} more lines; continue with start_line={s + len(chunk)}]" if rest > 0 else "")


@tool(effect=Effect.WRITE, idempotent=True)
def write_file(path: str, content: str, ctx: ToolContext) -> str:
    """Create or overwrite a file with the given content.

    Args:
        path: File path relative to the workspace root.
        content: The complete new file content.
    """
    _ws(ctx).write(path, content)
    return f"wrote {len(content)} chars to {path}"


@tool(effect=Effect.WRITE, idempotent=False)
def edit_file(path: str, old: str, new: str, ctx: ToolContext) -> str:
    """Replace an exact snippet in a file. ``old`` must appear exactly once.

    Args:
        path: File path relative to the workspace root.
        old: Exact existing text to replace (include enough context to be unique).
        new: Replacement text.
    """
    p = _ws(ctx).path(path)
    if not p.is_file():
        raise ToolError(f"'{path}' is not a file")
    text = p.read_text()
    n = text.count(old)
    if n == 0:
        raise ToolError(f"snippet not found in {path}. Re-read the file; whitespace must match exactly.")
    if n > 1:
        raise ToolError(f"snippet occurs {n} times in {path}; include more surrounding context")
    p.write_text(text.replace(old, new, 1))
    return f"edited {path}"


# edit_file is NOT idempotent (applying the same replacement twice can change
# the file twice), but it is often reconcilable: after a crash, look at the file.
# reconcile contract: return a result -> it happened; None -> it definitely did
# not happen (safe to run); raise -> can't tell (the runtime marks it IN_DOUBT).
def _edit_reconcile(path: str, old: str, new: str, ctx: ToolContext) -> str | None:
    text = _ws(ctx).path(path).read_text()
    has_old, has_new = old in text, new in text
    if has_new and not has_old:
        return f"edited {path}"
    if has_old and not has_new:
        return None
    raise ToolError("cannot tell whether the edit was applied (old and new text both present or both absent)")


edit_file.reconcile = _edit_reconcile


@tool
def search_files(pattern: str, ctx: ToolContext, path: str = ".", max_hits: int = 50) -> str:
    """Regex search across text files in the workspace (like grep -rn).

    Args:
        pattern: Python regular expression.
        path: Directory to search under.
        max_hits: Cap on matching lines returned.
    """
    try:
        rx = re.compile(pattern)
    except re.error as e:
        raise ToolError(f"bad regex: {e}") from e
    ws = _ws(ctx)
    hits = []
    for p in sorted(ws.path(path).rglob("*")):
        if not p.is_file() or any(part.startswith(".") for part in p.relative_to(ws.root).parts):
            continue
        try:
            for i, ln in enumerate(p.read_text().splitlines(), 1):
                if rx.search(ln):
                    hits.append(f"{p.relative_to(ws.root)}:{i}: {ln.strip()[:200]}")
                    if len(hits) >= max_hits:
                        return "\n".join(hits) + f"\n[stopped at {max_hits} hits]"
        except (UnicodeDecodeError, OSError):
            continue
    return "\n".join(hits) or "no matches"


@tool(effect=Effect.WRITE, idempotent=False, timeout=120)
async def shell(command: str, ctx: ToolContext, timeout_s: int = 60) -> str:
    """Run a shell command in the workspace root. Returns exit code, stdout and stderr.

    Args:
        command: Bash command line.
        timeout_s: Kill the command after this many seconds.
    """
    ws = _ws(ctx)
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET"))}
    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=ws.root,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,  # own process group, so a timeout kills children too
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=min(timeout_s, 110))
    except asyncio.TimeoutError:
        os.killpg(proc.pid, signal.SIGKILL)
        await proc.wait()
        raise ToolError(f"command timed out after {timeout_s}s and was killed") from None
    o, e = out.decode(errors="replace"), err.decode(errors="replace")
    res = f"exit code: {proc.returncode}"
    if o.strip():
        res += f"\n--- stdout ---\n{o.rstrip()}"
    if e.strip():
        res += f"\n--- stderr ---\n{e.rstrip()}"
    return res


def workspace_tools(*, allow_shell: bool = True) -> list[Tool]:
    ts = [list_files, read_file, write_file, edit_file, search_files]
    return ts + [shell] if allow_shell else ts
