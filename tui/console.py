from __future__ import annotations

"""Interactive tree view for agent execution trees.

An interactive renderer supporting:
- Collapsible/expandable agent nodes (whole subagent sessions)
- Collapsible/expandable thinking blocks and function details
- Keyboard navigation with cursor and viewport scrolling
- Status bar with shortcuts and execution state

Keyboard controls during live execution:
    j / ↓       Move cursor down
    k / ↑       Move cursor up
    Space       Toggle expand/collapse (or collapse enclosing block)
    n / N       Next / previous visible agent
    x / X       Next / previous visible agent exception
    g           Go to top of enclosing node
    G           Go to bottom of enclosing node
    PgUp/PgDn   Scroll by page
    Ctrl+C      Cancel execution (sets `cancel_event` when provided)

Additional controls in post-completion browser:
    q / Esc     Exit browser
"""
import re
import shutil
from io import StringIO
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from threading import Event
from typing import Any, Iterator, Mapping

from rich.cells import cell_len as _rich_cell_len
from rich.console import Console
from rich.markdown import Markdown
from wcwidth import wcswidth

from ._contracts import RightPaneInteractionContext, SelectedTreeStatus
from ..core import (
    Continuation,
    Function,
    IntermediateEvent,
    ModelStatusPart,
    ModelTextPart,
    Node,
    NodeState,
    NodeView,
    RetriableException,
    TokenBill,
    ThinkingBlockPart,
    ToolResultPart,
    ToolUsePart,
    UserTextPart,
)
from ..func_lib import ImageResult, status_update
from ..providers import ModelNames, Provider

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ANSI Constants
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"

FG: dict[str, str] = {
    "red": "\x1b[31m",
    "green": "\x1b[32m",
    "yellow": "\x1b[33m",
    "blue": "\x1b[34m",
    "magenta": "\x1b[35m",
    "cyan": "\x1b[36m",
    "white": "\x1b[37m",
    "gray": "\x1b[38;5;250m",
    "orange": "\x1b[38;5;208m",
    "steel_blue": "\x1b[38;5;110m",
}

BG_CURSOR = "\x1b[48;5;237m"
BG_STATUS_BAR = "\x1b[48;5;238m"
BG_STATUS_STATE = "\x1b[48;5;24m"
BG_STATUS_TOKENS = "\x1b[48;5;52m"

# Use the xterm 256-color palette on all terminals, including truecolor ones.
# Explicit hues keep rose and lavender from being approximated as gray by tmux.
_PROVIDER_FG = {
    Provider.OpenAI: "\x1b[38;5;73m",      # Muted teal, #5FAFAF
    Provider.Anthropic: "\x1b[38;5;181m",  # Rose, #D7AFAF
    Provider.Gemini: "\x1b[38;5;110m",     # Blue, #87AFD7
    Provider.xAI: "\x1b[38;5;146m",        # Lavender, #AFAFD7
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Glyphs
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

FOLD = "▸"
UNFOLD = "▾"
THINKING = "➰"
AGENT_GLYPH = "✨"
CODE_GLYPH = "⚙️ "
RESULT_GLYPH = "📤"
TEXT_GLYPH = "✒️ "
ARGS_GLYPH = "📋"
USER_GLYPH = "👤"
FUNCTION_GLYPH = "🧰"
VERT = "│"
TEE = "├─"
ELBOW = "└─"
BLANK = "   "

_SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
_MOUSE_SCROLL_ROWS = 5

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Helper Functions
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# ANSI CSI grammar:
#   parameter bytes   0x30-0x3F  => [0-?]
#   intermediate      0x20-0x2F  => [ -/]
#   final byte        0x40-0x7E  => [@-~]
_RE_COMPLETE_CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_RE_TRAILING_CSI = re.compile(r"\x1b\[[0-?]*[ -/]*$")
# Exception messages may contain terminal hyperlinks or other commands from
# upstream diagnostics. Strip those only for display, retaining raw copy text.
_RE_EXCEPTION_ESCAPE = re.compile(
    r"\x1b(?:\].*?(?:\x07|\x1b\\|$)"  # OSC (including hyperlinks).
    r"|[PX^_].*?(?:\x1b\\|$)"          # Other terminal control strings.
    r"|\[[0-?]*[ -/]*[@-~]?"          # Complete or truncated CSI.
    r"|[ -/]*[0-~])",                 # Other ESC commands, e.g. terminal reset.
    re.DOTALL,
)
_RE_EXCEPTION_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

def _color(
    text: str,
    *,
    fg: str | None = None,
    bold: bool = False,
    dim: bool = False,
) -> str:
    """Wrap text in ANSI color/style codes."""
    codes: list[str] = []
    if bold:
        codes.append(BOLD)
    if dim:
        codes.append(DIM)
    if fg:
        codes.append(FG.get(fg, ""))
    if not codes:
        return text
    return "".join(codes) + text + RESET


def _provider_color(text: str, provider: Provider | None) -> str:
    """Use the same provider color for model names and their scope's tree lines."""
    color = _PROVIDER_FG.get(provider)
    return f"{color}{text}{RESET}" if color else text


def _copy_text_to_clipboard_windows(text: str) -> bool:
    import ctypes
    from ctypes import wintypes

    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002
    GMEM_ZEROINIT = 0x0040

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32 = ctypes.WinDLL("user32", use_last_error=True)

    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.restype = ctypes.c_void_p

    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.argtypes = []
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p

    buffer = ctypes.create_unicode_buffer(text)
    size = ctypes.sizeof(buffer)
    handle = kernel32.GlobalAlloc(GMEM_MOVEABLE | GMEM_ZEROINIT, size)
    if not handle:
        return False

    locked = kernel32.GlobalLock(handle)
    if not locked:
        kernel32.GlobalFree(handle)
        return False

    try:
        ctypes.memmove(locked, ctypes.addressof(buffer), size)
    finally:
        kernel32.GlobalUnlock(handle)

    for _ in range(20):
        if user32.OpenClipboard(None):
            break
        time.sleep(0.01)
    else:
        kernel32.GlobalFree(handle)
        return False

    try:
        if not user32.EmptyClipboard():
            return False
        if not user32.SetClipboardData(CF_UNICODETEXT, handle):
            return False
        handle = None
        return True
    finally:
        user32.CloseClipboard()
        if handle:
            kernel32.GlobalFree(handle)


def _linux_clipboard_commands() -> list[list[str]]:
    commands: list[list[str]] = []
    if shutil.which("wl-copy"):
        commands.append(["wl-copy"])
    if shutil.which("xclip"):
        commands.append(["xclip", "-selection", "clipboard"])
    if shutil.which("xsel"):
        commands.append(["xsel", "--clipboard", "--input"])
    return commands


def _clipboard_copy_failure_message() -> str:
    if sys.platform.startswith("win"):
        return "Clipboard copy failed."
    if sys.platform == "darwin":
        if shutil.which("pbcopy") is None:
            return "Clipboard unavailable. Ensure pbcopy is installed."
        return "Clipboard copy failed."
    if not _linux_clipboard_commands():
        return "Clipboard unavailable. Install wl-copy, xclip, or xsel."
    return "Clipboard copy failed."


def _copy_text_to_clipboard(text: str) -> bool:
    if sys.platform.startswith("win"):
        return _copy_text_to_clipboard_windows(text)

    commands: list[list[str]] = []

    if sys.platform == "darwin":
        commands.append(["pbcopy"])
    else:
        commands.extend(_linux_clipboard_commands())

    for command in commands:
        try:
            subprocess.run(
                command,
                input=text,
                text=True,
                check=True,
                # Clipboard helpers often fork a background owner process.
                # Captured pipes can keep subprocess.run() waiting for that child.
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except (FileNotFoundError, OSError, subprocess.SubprocessError):
            continue

    return False


def _style_block(text: str, *codes: str) -> str:
    """Apply persistent ANSI styles across embedded RESET codes."""
    prefix = "".join(code for code in codes if code)
    if not prefix or not text:
        return text
    return prefix + text.replace(RESET, RESET + prefix) + RESET


_STATE_GLYPHS: dict[NodeState, tuple[str, str]] = {
    NodeState.Waiting: ("…", "yellow"),
    NodeState.Success: ("✔", "green"),
    NodeState.Error: ("✖", "red"),
    NodeState.Canceled: ("⏹", "yellow"),
}


def _state_glyph(state: NodeState, tick: int) -> tuple[str, str]:
    """Return (glyph, color) for the given node state."""
    if state is NodeState.Running:
        return (_SPINNER_FRAMES[tick % len(_SPINNER_FRAMES)], "cyan")
    return _STATE_GLYPHS.get(state, ("?", "white"))


_TERMINAL_STATES = frozenset({NodeState.Success, NodeState.Error, NodeState.Canceled})


def _has_output(nv: NodeView) -> bool:
    """Check if a node completed successfully with output."""
    return nv.state is NodeState.Success and nv.outputs is not None


def _has_error(nv: NodeView) -> bool:
    """Check if a node failed with an exception."""
    return nv.state is NodeState.Error and nv.exception is not None


def _type_glyph(fn: Function) -> str:
    """Return a type glyph for the function."""
    if fn.is_agent():
        return AGENT_GLYPH
    if fn.is_code():
        return CODE_GLYPH
    return "•"


def _preview_text(text: str, max_len: int = 60) -> str:
    """Return a short single-line preview of *text* for collapsed block headers.

    Strips leading whitespace, collapses the first meaningful line into at most
    *max_len* terminal cells, appending '…' if truncated.
    """
    if not text:
        return ""
    # Take the first non-empty line
    for raw_line in text.splitlines():
        stripped = raw_line.expandtabs(8).strip()
        if stripped:
            break
    else:
        return ""
    if stripped.isascii() and stripped.isprintable():
        return stripped if len(stripped) <= max_len else stripped[:max(0, max_len - 1)] + "…"
    # A collapsed preview must not measure an entire, potentially large
    # Unicode transcript on every redraw. Stop at the first overflowing cell.
    used = 0
    for _, cluster in _iter_cell_clusters(stripped):
        used += cell_len(cluster)
        if used > max_len:
            return stripped[:_visible_prefix_end(stripped, max(0, max_len - 1))] + "…"
    return stripped


def _strip_ansi(text: str) -> str:
    return _RE_COMPLETE_CSI.sub("", text)


def _exception_display_text(text: str) -> str:
    """Keep exception text inert while preserving tabs and line breaks."""
    return _RE_EXCEPTION_CONTROL.sub("", _RE_EXCEPTION_ESCAPE.sub("", text))


def _short_repr(
    value: Any, max_len: int = 40, *, fallback_text: str | None = None,
) -> str:
    """Short string representation, truncated if needed."""
    if isinstance(value, ImageResult):
        return _preview_text(value.status, max_len)
    try:
        s = repr(value)
    except Exception:
        s = fallback_text if fallback_text is not None else str(value)
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def _output_text(value: Any) -> str:
    """Render image results without accessing or stringifying their media bytes."""
    if isinstance(value, ImageResult):
        return f"{value.status}\n[image content]"
    return str(value)


def _format_args(
    inputs: Mapping[str, Any],
    max_len: int = 800,
    per_val_len: int = 120,
    *,
    input_texts: Mapping[str, str | None] | None = None,
) -> str:
    """Format function arguments as a compact string."""
    if not inputs:
        return ""
    rendered: list[tuple[str, str]] = []
    for k, v in inputs.items():
        rendered_val = _short_repr(
            v, per_val_len,
            fallback_text=input_texts.get(k) if input_texts is not None else None,
        )
        rendered.append((k, rendered_val))
    rendered.sort(key=lambda kv: len(kv[1]))
    items = [f"{k}={val}" for k, val in rendered]
    s = ", ".join(items)
    if len(s) > max_len:
        s = s[: max_len - 3] + "..."
    return s


def _render_markdown_lines(text: str, *, width: int) -> list[_RenderedBlockLine]:
    buffer = StringIO()
    console = Console(
        file=buffer,
        force_terminal=True,
        color_system="standard",
        width=max(1, width),
        # Rich honors an explicit width under TERM=dumb only with both dimensions.
        height=25,
        legacy_windows=False,
    )
    console.print(Markdown(text, hyperlinks=False), end="")
    rendered = buffer.getvalue()
    lines = rendered.splitlines() or [""]
    return [
        _RenderedBlockLine(
            text=_strip_ansi(line).rstrip(),
            styled_text=line,
        )
        for line in lines
    ] or [_RenderedBlockLine("")]


def _format_elapsed(nv: NodeView) -> str | None:
    """Return a colored elapsed time string, or None if <1s or not started."""
    start = nv.started_at
    if start is None:
        return None
    end: float | None = None
    if nv.state in _TERMINAL_STATES:
        end = nv.ended_at
    elapsed = max(0.0, ((end if end is not None else time.time()) - start))
    if elapsed < 1.0:
        return None
    s = f"{elapsed:.1f}s"
    if nv.state is NodeState.Running:
        body = _color(s, fg="red")
    else:
        body = _color(s, fg="green")
    return f" [{body}]"


def _skip_csi_sequence(s: str, start: int) -> int:
    """Return the index after a CSI sequence starting at *start*, or *start* if none."""
    match = _RE_COMPLETE_CSI.match(s, start)
    if match is None:
        match = _RE_TRAILING_CSI.match(s, start)
        if match is None:
            return start
    return match.end()


_cached_wcswidth = lru_cache(maxsize=4096)(wcswidth)


def cell_len(text: str) -> int:
    """Measure terminal cells consistently across supported Rich versions."""
    if text.isascii() and text.isprintable():
        return len(text)
    # Match Rich's cache bounds without retaining large transcript strings.
    width = _cached_wcswidth(text) if len(text) < 512 else wcswidth(text)
    # wcswidth rejects control characters. Retain Rich's existing handling of
    # those, including incomplete ANSI sequences, rather than a negative width.
    return _rich_cell_len(text) if width < 0 else width


def _iter_cell_clusters(s: str) -> Iterator[tuple[int, str]]:
    """Yield source endpoints and visible clusters without splitting modifiers."""
    cluster = ""
    end = 0
    i = 0
    n = len(s)
    while i < n:
        next_i = _skip_csi_sequence(s, i)
        if next_i != i:
            i = next_i
            continue
        character = s[i]
        if cluster and not (
            cell_len(character) == 0
            or cluster.endswith("\u200d")
            or "\U0001f3fb" <= character <= "\U0001f3ff"
            or (
                len(cluster) == 1
                and "\U0001f1e6" <= cluster <= "\U0001f1ff"
                and "\U0001f1e6" <= character <= "\U0001f1ff"
            )
        ):
            yield end, cluster
            cluster = ""
        cluster += character
        end = i + 1
        i += 1
    if cluster:
        yield end, cluster


def _visible_prefix_end(s: str, max_cols: int) -> int:
    """Return an ANSI-safe prefix that fits within *max_cols* terminal cells."""
    used = 0
    end = 0
    for slice_end, cluster in _iter_cell_clusters(s):
        size = cell_len(cluster)
        if used + size > max_cols:
            break
        used += size
        end = slice_end
    return end


def _needs_crop(line: str, max_cols: int) -> bool:
    """Return whether cropping should run, preserving legacy handling of malformed CSI."""
    return cell_len(_RE_COMPLETE_CSI.sub("", line)) > max_cols


def _crop_line(line: str, max_cols: int) -> str:
    """Crop a line to *max_cols* terminal cells, ANSI-safe."""
    if not _needs_crop(line, max_cols):
        return line
    chunk = line[:_visible_prefix_end(line, max_cols)]
    chunk = _RE_TRAILING_CSI.sub("", chunk)
    chunk = chunk.removesuffix("\x1b")
    return chunk + RESET


def _visible_len(s: str) -> int:
    """Terminal-cell width, excluding complete and trailing ANSI sequences."""
    return cell_len(_RE_TRAILING_CSI.sub("", _strip_ansi(s)))


def _wrap_line(line: str, width: int) -> Iterator[str]:
    """Fold a line by terminal cells, retaining text and ANSI styling."""
    if line and line.isascii() and line.isprintable():
        # Ordinary transcript text needs no Unicode or ANSI parsing on redraw.
        for start in range(0, len(line), width):
            yield line[start : start + width]
        return
    # Scan once: repeatedly clipping the remaining suffix makes a long CJK
    # exception quadratic, which would stall every live redraw.
    styles = ""
    start = 0
    used = 0
    previous_end = 0

    def retain_styles(chunk: str) -> None:
        nonlocal styles
        for match in _RE_COMPLETE_CSI.finditer(chunk):
            sequence = match.group()
            if sequence in ("\x1b[m", RESET):
                styles = ""
            elif sequence.endswith("m"):
                styles = styles.replace(sequence, "") + sequence

    for end, cluster in _iter_cell_clusters(line):
        size = cell_len(cluster)
        if used and used + size > width:
            chunk = line[start:previous_end]
            rendered = styles + chunk + (RESET if styles or "\x1b" in chunk else "")
            yield _crop_line(rendered, width) if used > width else rendered
            retain_styles(chunk)
            start = previous_end
            used = 0
        used += size
        previous_end = end
    chunk = styles + line[start:]
    # A viewport narrower than one glyph cannot show that glyph.
    yield _crop_line(chunk, width) if _visible_len(chunk) > width else chunk


def _visible_index_of_any(s: str, targets: set[str]) -> int | None:
    """Return the visible-column index of the first matching glyph in *s*."""
    positions = [position for target in targets if (position := s.find(target)) >= 0]
    return _visible_len(s[:min(positions)]) if positions else None


def _highlight_line(line: str, width: int) -> str:
    """Apply background highlight across the entire visible row width."""
    padded = line
    vis_len = _visible_len(padded)
    if vis_len < width:
        padded += " " * (width - vis_len)
    return f"{BG_CURSOR}{padded.replace(RESET, RESET + BG_CURSOR)}{RESET}"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Line Metadata
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@dataclass
class LineInfo:
    """Metadata for a single displayed line in the flat list."""

    key: str | None = None
    expandable: bool = False
    default_collapsed: bool = False
    is_node_header: bool = False
    is_agent_header: bool = False
    is_exception_target: bool = False
    toggle_col: int | None = None
    anchors: tuple[str, ...] = ()
    # Source text of the selected element, shared by all its display rows.
    # Function headers retain sections and join them only when copied.
    # None means unavailable; an empty string is a valid clipboard payload.
    copy_text: str | _FunctionCopyText | None = None


@dataclass
class NodeRange:
    start: int
    end: int
    key: str
    is_agent: bool


@dataclass
class _SubtreeRows:
    """Styled rows and subtree-relative navigation ranges, shared after layout."""

    lines: list[str] = field(default_factory=list)
    infos: list[LineInfo] = field(default_factory=list)
    ranges: list[NodeRange] = field(default_factory=list)
    has_live_rows: bool = False
    has_repeated_nodes: bool = False

    def append_subtree(self, child: _SubtreeRows) -> None:
        offset = len(self.lines)
        self.lines.extend(child.lines)
        self.infos.extend(child.infos)
        self.ranges.extend(
            NodeRange(r.start + offset, r.end + offset, r.key, r.is_agent)
            for r in child.ranges
        )
        self.has_live_rows |= child.has_live_rows
        self.has_repeated_nodes |= child.has_repeated_nodes


@dataclass
class _CachedSubtree:
    view: NodeView
    # The parent supplies the connector, continuation rails and tool-call anchor.
    placement: tuple[str, bool, Provider | None, tuple[str, ...]]
    invocation_args: Mapping[str, Any] | None
    rows: _SubtreeRows


@dataclass(frozen=True)
class _RenderedBlockLine:
    text: str
    fg: str | None = None
    dim: bool = False
    bold: bool = False
    styled_text: str | None = None


@dataclass(frozen=True)
class _NodeOutcomeTarget:
    key: str
    text: str


@dataclass(frozen=True)
class _FunctionCopyText:
    sections: tuple[tuple[str, str], ...]

    def to_text(self) -> str:
        return "\n\n".join(f"{label}:\n{text}" for label, text in self.sections)


def _node_outcome_target(view: NodeView) -> _NodeOutcomeTarget | None:
    """Resolve the outcome displayed for a node, independently of selection."""
    if view.state in (NodeState.Error, NodeState.Canceled):
        if view.exception is None:
            return None
        prefix = "ae" if view.fn.is_agent() else "ce"
        return _NodeOutcomeTarget(f"{prefix}:{view.id}", str(view.exception))
    if view.state is not NodeState.Success:
        return None
    if view.fn.is_agent():
        for idx in range(len(view.transcript) - 1, -1, -1):
            part = view.transcript[idx]
            if isinstance(part, ModelTextPart):
                return _NodeOutcomeTarget(f"tp:{view.id}:{idx}:model", part.text)
        prefix = "ao"
    else:
        prefix = "cr"
    if view.outputs is None:
        return None
    return _NodeOutcomeTarget(f"{prefix}:{view.id}", _output_text(view.outputs))


def _function_copy_text(
    inputs: Mapping[str, str | None],
    outcome: str | None,
    *,
    outcome_label: str = "result",
) -> _FunctionCopyText | None:
    """Share captured source strings without duplicating large values on redraw."""
    sections: list[tuple[str, str]] = []
    for name, text in inputs.items():
        if text is None:
            return None
        sections.append((name, text))
    if outcome is not None:
        sections.append((outcome_label, outcome))
    return _FunctionCopyText(tuple(sections)) if sections else None


def _argument_texts(inputs: Mapping[str, Any]) -> dict[str, str | None]:
    """Convert each argument once for both its header copy and detail rows."""
    texts: dict[str, str | None] = {}
    for name, value in inputs.items():
        try:
            texts[name] = _output_text(value)
        except Exception:
            # Preserve repr-based previews when complete text is unavailable.
            texts[name] = None
    return texts


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Interactive Tree Renderer
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class ConsoleRender:
    """Interactive renderer for a `NodeView` tree with cursor navigation and
    collapsible sections that yields an ANSI string intended for display in a
    terminal.

    - Maintains the most recent `NodeView` snapshot and can re-render it on
      demand for spinner ticks, resize handling, and interactive navigation.
    - Renders into a scrollable viewport (terminal height minus one status-bar
      row) with a highlighted cursor line and automatic scroll tracking.
    - Uses ANSI colors, Unicode box-drawing connectors, and fold/unfold
      indicators suitable for modern terminal emulators.

    Collapse / expand behaviour:
    - Every node and detail section (thinking blocks, user/model text blocks,
      code args/results, and synthetic function rows) has a collapse key and a
      per-item default: agent nodes default *expanded*, code-function nodes
      and detail sections default *collapsed*.
    - User overrides are stored in `_collapse_overrides` and persist for the
      lifetime of the renderer. `toggle_expanded()` flips the item under the
      cursor; if the cursor sits on non-expandable content it walks backwards
      to the nearest expandable parent and collapses it, moving the cursor to
      that header so it stays visible.

    Transcript ↔ children correlation:
    - The renderer walks `NodeView.transcript` sequentially. For each
      `ToolUsePart`, it looks up `NodeView.transcript_child_map` (keyed by
      `id(part)`) to find the corresponding child `NodeView`.
    - If a child node exists, its subtree is rendered inline at the matching
      transcript position.
    - If no child node exists, the function call still renders as a synthetic
      expandable row backed by the `ToolUsePart` / `ToolResultPart` pair, so
      pending calls and failures remain visible.
    - `ThinkingBlockPart` entries are rendered as collapsible sections in
      transcript order, naturally interleaved with child nodes.
    - No positional or ordinal assumptions are made between transcript entries
      and children; correlation is entirely via `tool_use_id` matching done
      by the framework when building `NodeView`.

    Thread safety:
    - All mutable state is protected by `_lock`.
    - Navigation methods (`navigate_up`, `navigate_down`, `toggle_expanded`,
      `go_top`, `go_bottom`, `page_up`, `page_down`, `jump_prev_agent`,
      `jump_next_agent`, `collapse_enclosing_agent`, `expand_all_nodes`,
      `collapse_all_nodes`) are safe to call while the renderer is active.

    Follow mode:
    - When `follow=True` (the default), the cursor automatically tracks the
      last line of output so new content is always visible. Any manual
      navigation disables follow mode; `go_bottom()` re-enables it when the
      cursor reaches the overall last line.

    Intended usage for a terminal UI:
    - Create `ConsoleRender(...)` and call `run(node)`.
    - `run(node)` delegates terminal ownership and event-loop orchestration to
      the shared session driver, while `ConsoleRender` remains the single-tree
      viewport renderer/controller.
    """

    def __init__(
        self,
        cancel_event: Event | None = None,
        *,
        spinner_hz: float = 10.0,
        follow: bool = True,
    ) -> None:
        """Initialise the interactive tree renderer."""
        self.spinner_hz = max(1.0, float(spinner_hz))
        self._cancel_event = cancel_event
        self._last_view: NodeView | None = None
        self._root_id: int | None = None
        self._t0 = time.monotonic()
        self._lock = threading.Lock()
        self._cached_root_markdown: tuple[tuple[str, int], list[_RenderedBlockLine]] | None = None

        # Navigation state
        self._cursor: int = 0
        self._scroll_offset: int = 0
        self._follow_mode: bool = follow
        self._selected_key: str | None = None
        self._selected_anchor: str | None = None
        self._selected_anchor_occurrence: int = 0

        # Collapse state: per-key overrides over per-item defaults
        self._collapse_overrides: dict[str, bool] = {}

        # Latest layout, with reusable completed subtrees at the current width.
        self._subtree_cache: dict[str, _CachedSubtree] = {}
        self._lines: list[str] = []
        self._line_infos: list[LineInfo] = []
        # Layout invariant: for a given NodeView snapshot, terminal width,
        # and expansion state, row identities, ordering, and navigation
        # metadata must remain stable across redraws. Spinners and elapsed
        # timers may change displayed text without affecting layout.
        #
        # Any new feature that can change layout independently of these
        # inputs must also set _layout_dirty = True.
        self._layout_dirty = True
        self._shortcut_flags: tuple[bool, bool, bool] | None = None
        self._token_bill: dict[Provider, TokenBill] | None = None
        self._tree_rows: int = 1

        # Node-scoped navigation ranges.
        self._node_ranges: list[NodeRange] = []
        # Terminal width cached at each render cycle (used for text wrapping)
        self._cols: int = 80

    # ── Collapse state helpers ────────────────────────────────────────────

    def _is_collapsed(self, key: str, default: bool) -> bool:
        return self._collapse_overrides.get(key, default)

    def _set_collapsed(self, key: str, collapsed: bool, *, row: int) -> None:
        if self._collapse_overrides.get(key) == collapsed:
            return
        self._collapse_overrides[key] = collapsed
        self._layout_dirty = True
        # The last layout already identifies the owning node and all ancestors.
        for node in self._node_ranges:
            if node.start <= row <= node.end:
                self._subtree_cache.pop(node.key, None)

    def _terminal_root_result_target_locked(self) -> _NodeOutcomeTarget | None:
        view = self._last_view
        try:
            return _node_outcome_target(view) if view is not None else None
        except Exception:
            # A value may have a usable repr for its preview but a failing str.
            return None

    def _rendered_root_result_lines_locked(
        self,
        view: NodeView,
        target: _NodeOutcomeTarget | None,
        key: str,
        content_prefix: str,
    ) -> list[_RenderedBlockLine] | None:
        if view.id != self._root_id or view.state is not NodeState.Success:
            return None
        if target is None or target.key != key:
            return None
        if (
            isinstance(view.outputs, ImageResult)
            and key in (f"ao:{view.id}", f"cr:{view.id}")
        ):
            # Use plain result rows for images; final assistant text still uses Markdown.
            return None
        width = max(1, self._cols - _visible_len(content_prefix))
        cache_key = (target.text, width)
        if self._cached_root_markdown is None or self._cached_root_markdown[0] != cache_key:
            self._cached_root_markdown = (cache_key, _render_markdown_lines(target.text, width=width))
        return self._cached_root_markdown[1]

    def _selected_copy_text_locked(self) -> str | _FunctionCopyText | None:
        if 0 <= self._cursor < len(self._line_infos):
            return self._line_infos[self._cursor].copy_text
        return None

    def copy_selected_text(self) -> bool:
        success, _ = self.copy_selected_text_with_feedback()
        return success

    def copy_selected_text_with_feedback(self) -> tuple[bool, str | None]:
        with self._lock:
            text = self._selected_copy_text_locked()
        if text is None:
            return False, None
        if isinstance(text, _FunctionCopyText):
            text = text.to_text()
        if _copy_text_to_clipboard(text):
            return True, None
        return False, _clipboard_copy_failure_message()

    def focus_terminal_result(self) -> bool:
        with self._lock:
            target = self._terminal_root_result_target_locked()
            if target is None:
                return False

            if self._root_id is not None:
                self._set_collapsed(f"n:{self._root_id}", False, row=0)
            self._set_collapsed(target.key, False, row=0)
            if self._last_view is not None:
                for event in self._last_view.intermediate_events:
                    position = event.position
                    source_key = f"tp:{self._last_view.id}:{position.part_index}:model"
                    if source_key == target.key and position.text_offset:
                        self._set_collapsed(f"{source_key}:{position.text_offset}", False, row=0)
            self._follow_mode = False
            self._selected_key = None
            self._selected_anchor = target.key
            # Resolve the last row after expansion, regardless of result size.
            self._selected_anchor_occurrence = -1

            matches = [
                idx
                for idx, info in enumerate(self._line_infos)
                if info.key == target.key or target.key in info.anchors
            ]
            if matches:
                self._cursor = matches[-1]
            return True

    # ── Navigation (all acquire lock) ─────────────────────────────────────

    def _remember_selection(self) -> None:
        if 0 <= self._cursor < len(self._line_infos):
            info = self._line_infos[self._cursor]
            self._selected_key = info.key
            self._selected_anchor = info.key or (info.anchors[0] if info.anchors else None)
            self._selected_anchor_occurrence = 0
            # Keyed rows resolve to the first match. Only wrapped/detail rows
            # need their occurrence within a shared anchor.
            if info.key is None and self._selected_anchor is not None:
                for idx in range(self._cursor + 1):
                    candidate = self._line_infos[idx]
                    if (
                        candidate.key == self._selected_anchor
                        or self._selected_anchor in candidate.anchors
                    ):
                        self._selected_anchor_occurrence += 1
                self._selected_anchor_occurrence = max(
                    0, self._selected_anchor_occurrence - 1
                )
        else:
            self._selected_key = None
            self._selected_anchor = None
            self._selected_anchor_occurrence = 0

    @staticmethod
    def _visible_children(nv: NodeView) -> tuple[NodeView, ...]:
        """Exclude status-update invocations from the displayed tree."""
        return tuple(child for child in nv.children if child.fn is not status_update)

    def _iter_node_keys(self, nv: NodeView) -> list[str]:
        keys = [f"n:{nv.id}"]
        for child in self._visible_children(nv):
            keys.extend(self._iter_node_keys(child))
        return keys

    def _set_cursor(self, new_cursor: int, *, disable_follow: bool = True) -> None:
        if disable_follow:
            self._follow_mode = False
        max_pos = max(0, len(self._lines) - 1)
        self._cursor = max(0, min(new_cursor, max_pos))
        self._remember_selection()

    def _navigate(self, new_cursor: int) -> None:
        self._set_cursor(new_cursor, disable_follow=True)

    def _toggle_line_locked(self, line_idx: int) -> bool:
        if not (0 <= line_idx < len(self._line_infos)):
            return False
        info = self._line_infos[line_idx]
        if not info.expandable or info.key is None:
            return False
        current = self._is_collapsed(info.key, info.default_collapsed)
        self._set_collapsed(info.key, not current, row=line_idx)
        self._remember_selection()
        return True

    def _toggle_expanded_locked(self) -> None:
        if not (0 <= self._cursor < len(self._line_infos)):
            return

        if self._toggle_line_locked(self._cursor):
            return

        anchors = self._line_infos[self._cursor].anchors
        node = self._find_node_range(self._cursor, min_size=2)
        for i in range(self._cursor - 1, -1, -1):
            parent_info = self._line_infos[i]
            if (
                parent_info.expandable
                and parent_info.key is not None
                and (
                    parent_info.key in anchors
                    or (node is not None and i == node.start)
                    # Preserve the existing fallback for standalone footer rows.
                    or (not anchors and node is None)
                )
            ):
                self._set_collapsed(parent_info.key, True, row=i)
                self._set_cursor(i, disable_follow=True)
                return

    def handle_click(self, x: int, y: int, *, button: str = "left") -> None:
        with self._lock:
            if button == "wheel_up":
                self._navigate(self._cursor - _MOUSE_SCROLL_ROWS)
                return
            if button == "wheel_down":
                self._navigate(self._cursor + _MOUSE_SCROLL_ROWS)
                return
            if button != "left":
                return
            if y < 0 or y >= self._tree_rows:
                return
            line_idx = self._scroll_offset + y
            if not (0 <= line_idx < len(self._line_infos)):
                return

            info = self._line_infos[line_idx]
            if line_idx == self._cursor:
                self._toggle_expanded_locked()
                return

            self._set_cursor(line_idx, disable_follow=True)
            if info.toggle_col is not None and x == info.toggle_col:
                self._toggle_line_locked(line_idx)

    def navigate_up(self) -> None:
        with self._lock:
            self._navigate(self._cursor - 1)

    def navigate_down(self) -> None:
        with self._lock:
            self._navigate(self._cursor + 1)

    def move_up(self) -> None:
        self.navigate_up()

    def move_down(self) -> None:
        self.navigate_down()

    def page_up(self) -> None:
        with self._lock:
            page = max(1, self._tree_rows - 2)
            self._navigate(self._cursor - page)

    def page_down(self) -> None:
        with self._lock:
            page = max(1, self._tree_rows - 2)
            self._navigate(self._cursor + page)

    def _find_node_range(
        self,
        cursor: int,
        *,
        min_size: int = 1,
        agent_only: bool = False,
    ) -> NodeRange | None:
        best: NodeRange | None = None
        best_size = (max(0, len(self._lines) - 1) + 1) + 1
        for rng in self._node_ranges:
            if rng.start <= cursor <= rng.end:
                if agent_only and not rng.is_agent:
                    continue
                size = rng.end - rng.start + 1
                if size < min_size:
                    continue
                if size < best_size:
                    best = rng
                    best_size = size
        return best

    def go_top(self) -> None:
        with self._lock:
            rng = self._find_node_range(self._cursor)
            if rng is None:
                return
            if rng.start == rng.end:
                larger = self._find_node_range(self._cursor, min_size=2)
                if larger is not None:
                    rng = larger
            self._set_cursor(rng.start, disable_follow=True)

    def go_bottom(self) -> None:
        with self._lock:
            rng = self._find_node_range(self._cursor)
            if rng is None:
                return
            if rng.start == rng.end:
                larger = self._find_node_range(self._cursor, min_size=2)
                if larger is not None:
                    rng = larger
            self._set_cursor(rng.end, disable_follow=True)
            if rng.end >= max(0, len(self._lines) - 1):
                self._follow_mode = True

    def jump_prev_agent(self) -> None:
        with self._lock:
            targets = [
                idx
                for idx, info in enumerate(self._line_infos)
                if info.is_agent_header
            ]
            if not targets:
                return
            prev = [idx for idx in targets if idx < self._cursor]
            target = prev[-1] if prev else targets[0]
            self._set_cursor(target, disable_follow=True)

    def jump_next_agent(self) -> None:
        with self._lock:
            targets = [
                idx
                for idx, info in enumerate(self._line_infos)
                if info.is_agent_header
            ]
            if not targets:
                return
            nxt = [idx for idx in targets if idx > self._cursor]
            target = nxt[0] if nxt else targets[-1]
            self._set_cursor(target, disable_follow=True)

    def _jump_exception(self, *, forward: bool) -> None:
        with self._lock:
            targets = [
                idx for idx, info in enumerate(self._line_infos)
                if info.is_exception_target
            ]
            if not targets:
                return
            if forward:
                target = next((idx for idx in targets if idx > self._cursor), targets[-1])
            else:
                target = next((idx for idx in reversed(targets) if idx < self._cursor), targets[0])
            self._set_cursor(target, disable_follow=True)

    def jump_next_exception(self) -> None:
        self._jump_exception(forward=True)

    def jump_prev_exception(self) -> None:
        self._jump_exception(forward=False)

    def toggle_expanded(self) -> None:
        with self._lock:
            self._toggle_expanded_locked()

    def toggle(self) -> None:
        self.toggle_expanded()

    def expand_all_nodes(self) -> None:
        with self._lock:
            if self._last_view is None:
                return
            self._subtree_cache.clear()
            self._layout_dirty = True
            for key in self._iter_node_keys(self._last_view):
                self._collapse_overrides[key] = False

    def collapse_all_nodes(self) -> None:
        with self._lock:
            if self._last_view is None:
                return
            self._subtree_cache.clear()
            self._layout_dirty = True
            for key in self._iter_node_keys(self._last_view):
                self._collapse_overrides[key] = True
            self._set_cursor(0, disable_follow=True)

    def collapse_enclosing_agent(self) -> None:
        with self._lock:
            rng = self._find_node_range(self._cursor, min_size=1, agent_only=True)
            if rng is None:
                return
            self._set_collapsed(rng.key, True, row=rng.start)
            self._set_cursor(rng.start, disable_follow=True)

    def reset_for_browse(self) -> None:
        with self._lock:
            self._follow_mode = False
            self._set_cursor(0, disable_follow=False)

    # ── Render state update and frame building ────────────────────────────

    def _adopt_root_view_locked(self, view: NodeView) -> None:
        if view is not self._last_view:
            self._layout_dirty = True
            self._token_bill = None
        if self._root_id is not None and view.id != self._root_id:
            self._collapse_overrides.clear()
            self._subtree_cache.clear()
            self._cached_root_markdown = None
            self._cursor = 0
            self._scroll_offset = 0
            self._selected_key = None
            self._selected_anchor = None
            self._selected_anchor_occurrence = 0
            self._follow_mode = True
            self._lines = []
            self._line_infos = []
            self._shortcut_flags = None
            self._node_ranges = []
        self._root_id = view.id
        self._last_view = view

    def assign_view(self, view: NodeView | None) -> None:
        with self._lock:
            if view is None:
                return
            if (
                self._last_view is not None
                and view.id == self._last_view.id
                and view.update_seqnum == self._last_view.update_seqnum
            ):
                return
            self._adopt_root_view_locked(view)

    def set_cancel_event(self, cancel_event: Event | None) -> None:
        with self._lock:
            self._cancel_event = cancel_event

    def cancel_event(self) -> Event | None:
        with self._lock:
            return self._cancel_event

    def apply_action(self, action: str) -> None:
        action_map = {
            "move_up": self.navigate_up,
            "move_down": self.navigate_down,
            "page_up": self.page_up,
            "page_down": self.page_down,
            "toggle": self.toggle_expanded,
            "go_top": self.go_top,
            "go_bottom": self.go_bottom,
            "next_agent": self.jump_next_agent,
            "prev_agent": self.jump_prev_agent,
            "next_exception": self.jump_next_exception,
            "prev_exception": self.jump_prev_exception,
            "collapse_agent": self.collapse_enclosing_agent,
            "expand_all": self.expand_all_nodes,
            "collapse_all": self.collapse_all_nodes,
            "copy_result": self.copy_selected_text,
            "focus_result": self.focus_terminal_result,
        }
        handler = action_map.get(action)
        if handler is None:
            raise ValueError(f"Unknown ConsoleRender action: {action}")
        handler()

    def handle_mouse_event(self, x: int, y: int, *, button: str = "left") -> None:
        self.handle_click(x, y, button=button)

    def _selected_tree_status_locked(self) -> SelectedTreeStatus:
        token_bill = {}
        state = None
        can_cancel = False
        cancel_pending = False
        if self._last_view is not None:
            if self._token_bill is None:
                self._token_bill = self._last_view.total_tree_token_bill()
            token_bill = self._token_bill.copy()
            state = self._last_view.state
            can_cancel = (
                self._cancel_event is not None
                and self._last_view.state not in _TERMINAL_STATES
            )
            cancel_pending = bool(self._cancel_event and self._cancel_event.is_set())

        return SelectedTreeStatus(
            cursor_line=(self._cursor + 1) if self._lines else 0,
            total_lines=len(self._lines),
            state=state,
            cancel_pending=cancel_pending,
            can_cancel=can_cancel,
            token_bill=token_bill,
        )

    def selected_tree_status(self) -> SelectedTreeStatus:
        with self._lock:
            return self._selected_tree_status_locked()

    def _right_pane_context_locked(self) -> RightPaneInteractionContext:
        has_lines = bool(self._lines)
        if self._shortcut_flags is None:
            self._shortcut_flags = (
                any(info.expandable for info in self._line_infos),
                sum(1 for info in self._line_infos if info.is_agent_header) > 1,
                any(info.is_exception_target for info in self._line_infos),
            )
        can_expand, can_jump, can_jump_exceptions = self._shortcut_flags
        result_target = self._terminal_root_result_target_locked()
        is_terminal = bool(
            self._last_view and self._last_view.state in _TERMINAL_STATES
        )
        return RightPaneInteractionContext(
            has_lines=has_lines,
            can_expand_collapse=can_expand,
            can_jump_agents=can_jump,
            can_jump_exceptions=can_jump_exceptions,
            follow_mode=self._follow_mode,
            is_terminal=is_terminal,
            can_copy_selected_text=self._selected_copy_text_locked() is not None,
            can_focus_root_result=result_target is not None,
        )

    def right_pane_context(self) -> RightPaneInteractionContext:
        with self._lock:
            return self._right_pane_context_locked()

    def render_body(
        self,
        *,
        width: int,
        height: int,
        view: NodeView | None = None,
        tick: int | None = None,
    ) -> str:
        with self._lock:
            return self._render_locked(
                view,
                width=width,
                height=height,
                tick=tick,
            )

    def _render_locked(
        self,
        view: NodeView | None,
        *,
        width: int,
        height: int,
        tick: int | None = None,
    ) -> str:
        if view is not None:
            self._adopt_root_view_locked(view)
        if self._last_view is None:
            cols = max(1, width)
            rows = max(1, height)
            self._cols = cols
            self._tree_rows = rows
            placeholder = _crop_line("(waiting for data...)", cols)
            if _visible_len(placeholder) < cols:
                placeholder = placeholder + " " * (cols - _visible_len(placeholder))
            output = [placeholder]
            while len(output) < rows:
                output.append(" " * cols)
            return "\n".join(output)

        tick = self._tick() if tick is None else tick
        cancel_pending = bool(self._cancel_event and self._cancel_event.is_set())

        cols = max(1, width)
        if self._cols != cols:
            self._cols = cols
            self._subtree_cache.clear()
            self._layout_dirty = True

        tree = self._build_node(
            self._last_view,
            prefix="",
            is_last=True,
            tick=tick,
            cancel_pending=cancel_pending,
        )
        lines, infos = tree.lines, tree.infos
        self._node_ranges = tree.ranges

        # Cancellation footer
        root_state = self._last_view.state
        if cancel_pending and root_state not in _TERMINAL_STATES:
            lines.append("")
            infos.append(LineInfo())
            lines.append(_color("Cancelation pending ...", fg="magenta", bold=True))
            infos.append(LineInfo())

        # Spinners and clocks change text in place. The cancellation footer
        # can change the row count even without a new snapshot.
        layout_changed = self._layout_dirty or len(infos) != len(self._line_infos)
        self._lines = lines
        self._line_infos = infos
        if layout_changed:
            self._shortcut_flags = None
            self._layout_dirty = False
        # Repeated nodes require first-match resolution, and 'r' requests the last match.
        if layout_changed or tree.has_repeated_nodes or self._selected_anchor_occurrence == -1:
            self._restore_selection()

        return self._render_viewport(rows=height, cols=self._cols)

    def _restore_selection(self) -> None:
        lines, infos = self._lines, self._line_infos
        if self._follow_mode:
            self._cursor = max(0, len(lines) - 1)
        else:
            resolved: int | None = None
            if self._selected_key is not None:
                for idx, info in enumerate(infos):
                    if info.key == self._selected_key or self._selected_key in info.anchors:
                        resolved = idx
                        break
            if resolved is None and self._selected_anchor is not None:
                matching = [
                    idx
                    for idx, info in enumerate(infos)
                    if info.key == self._selected_anchor
                    or self._selected_anchor in info.anchors
                ]
                if matching:
                    resolved = matching[
                        min(self._selected_anchor_occurrence, len(matching) - 1)
                    ]
            if resolved is not None:
                self._cursor = resolved

        max_pos = max(0, len(lines) - 1)
        self._cursor = max(0, min(self._cursor, max_pos))
        self._remember_selection()

    # ── Tree building (recursive) ─────────────────────────────────────────

    def _build_node(
        self,
        nv: NodeView,
        prefix: str,
        is_last: bool,
        tick: int,
        cancel_pending: bool,
        *,
        depth: int = 0,
        anchors: tuple[str, ...] = (),
        invocation_args: Mapping[str, Any] | None = None,
        parent_provider: Provider | None = None,
    ) -> _SubtreeRows:
        key = f"n:{nv.id}"
        placement = (prefix, is_last, parent_provider, anchors)
        cached = self._subtree_cache.get(key)
        if (
            cached is not None
            and cached.view is nv
            and cached.placement == placement
            and cached.invocation_args is invocation_args
        ):
            return cached.rows

        elapsed_is_live = nv.started_at is not None and nv.ended_at is None
        rows = _SubtreeRows(has_live_rows=nv.state not in _TERMINAL_STATES or elapsed_is_live)
        lines, infos = rows.lines, rows.infos
        is_agent = nv.fn.is_agent()
        # Retain the existing task-input display, adding invocation controls
        # (such as provider) that exist only in the originating tool call.
        display_inputs = nv.inputs if invocation_args is None else {**invocation_args, **nv.inputs}

        # Determine expandability
        visible_children = self._visible_children(nv)
        has_children = bool(visible_children)
        has_transcript_rows = any(
            isinstance(
                p,
                (
                    ThinkingBlockPart,
                    UserTextPart,
                    ModelTextPart,
                    ModelStatusPart,
                    ToolUsePart,
                    ToolResultPart,
                ),
            )
            for p in nv.transcript
        )
        has_usage = nv.usage is not None
        has_inputs = bool(display_inputs)
        has_result = _has_output(nv)
        has_error = _has_error(nv) or (
            nv.state is NodeState.Canceled and nv.exception is not None
        )
        has_details = (
            has_children
            or has_transcript_rows
            or has_usage
            or has_result
            or has_error
            or has_inputs
            or bool(nv.intermediate_events)
        )
        if nv.fn.is_code():
            has_details = True

        # Defaults: agents expanded, code functions collapsed
        default_collapsed = not is_agent
        collapsed = self._is_collapsed(key, default_collapsed)

        input_texts = _argument_texts(display_inputs)
        try:
            outcome = _node_outcome_target(nv)
            copy_text = _function_copy_text(
                input_texts,
                outcome.text if outcome is not None else None,
                outcome_label=(
                    "canceled" if nv.state is NodeState.Canceled
                    else "error" if nv.state is NodeState.Error
                    else "result"
                ),
            )
        except Exception:
            # Clipboard-only formatting must not break a valid collapsed preview.
            outcome = None
            copy_text = None

        # ── Header line ──────────────────────────────────────────────────

        header = self._build_header_line(
            nv,
            tick,
            cancel_pending,
            has_details,
            collapsed,
        )

        # Summary / inline content
        if collapsed:
            parts = self._build_collapsed_summary(
                nv, has_children, is_agent, display_inputs, input_texts, outcome,
            )
            if parts:
                header += f" {_color(' | '.join(parts), dim=True)}"

        # Emit header
        if depth > 0:
            connector = _provider_color(ELBOW if is_last else TEE, parent_provider)
            line_text = f"{prefix}{connector} {header}"
        else:
            # Root node: no connector
            line_text = header

        lines.append(line_text)
        infos.append(
            LineInfo(
                key=key,
                expandable=has_details,
                default_collapsed=default_collapsed,
                is_node_header=True,
                is_agent_header=is_agent,
                is_exception_target=is_agent and collapsed and _has_error(nv),
                toggle_col=_visible_index_of_any(line_text, {FOLD, UNFOLD}),
                anchors=anchors,
                copy_text=copy_text,
            )
        )

        if not collapsed:
            # Extend the prefix with a continuation rail for non-last siblings.
            parent_rail = _provider_color(VERT, parent_provider) + "  "
            child_prefix = "" if depth == 0 else prefix + (BLANK if is_last else parent_rail)

            # Color only this scope's rail; ancestor rails retain their own colors.
            # Keep trailing spaces outside ANSI spans (backoff rows replace two).
            rail = _provider_color(VERT, nv.provider if is_agent else None)
            detail_prefix = child_prefix + rail + "    "
            content_prefix = child_prefix + rail + "      "

            self._emit_arguments(nv, display_inputs, input_texts, detail_prefix, content_prefix, lines, infos)
            if is_agent:
                self._emit_agent_details(
                    nv, outcome, child_prefix, detail_prefix, content_prefix,
                    tick, cancel_pending, rows, depth=depth,
                )
            else:
                self._emit_code_details(nv, outcome, detail_prefix, content_prefix, lines, infos)
                for idx, child in enumerate(visible_children):
                    rows.append_subtree(self._build_node(
                        child, child_prefix, idx == len(visible_children) - 1,
                        tick, cancel_pending, depth=depth + 1,
                    ))

        rows.ranges.append(NodeRange(0, len(lines) - 1, key, is_agent))
        if not rows.has_live_rows:
            self._subtree_cache[key] = _CachedSubtree(nv, placement, invocation_args, rows)
        return rows

    # ── Header / summary helpers ──────────────────────────────────────────

    def _build_header_line(
        self,
        nv: NodeView,
        tick: int,
        cancel_pending: bool,
        has_details: bool,
        collapsed: bool,
    ) -> str:
        """Return the formatted header string for a node (glyph … elapsed)."""
        glyph, color = _state_glyph(nv.state, tick)
        if cancel_pending and nv.state in (NodeState.Waiting, NodeState.Running):
            color = "magenta"

        type_g = _type_glyph(nv.fn)

        # Collapse indicator
        indicator = (f"{FOLD} " if collapsed else f"{UNFOLD} ") if has_details else "  "

        header = (
            f"{_color(glyph, fg=color, bold=True)} {indicator}"
            f"{type_g} {_color(nv.fn.name, bold=True)}"
        )

        model = ModelNames.get(nv.provider) if nv.fn.is_agent() else None
        if model:
            header += f" {_provider_color(model, nv.provider)}"

        elapsed = _format_elapsed(nv)
        if elapsed:
            header += elapsed

        return header

    def _build_collapsed_summary(
        self,
        nv: NodeView,
        has_children: bool,
        is_agent: bool,
        inputs: Mapping[str, Any],
        input_texts: Mapping[str, str | None],
        outcome: _NodeOutcomeTarget | None,
    ) -> list[str]:
        """Return summary fragments for a collapsed node."""
        parts: list[str] = []
        if is_agent and inputs:
            args = _format_args(inputs, max_len=100, per_val_len=40, input_texts=input_texts)
            if args:
                parts.append(args)
        if has_children:
            visible_children = self._visible_children(nv)
            n_agent_fns = sum(1 for c in visible_children if c.fn.is_agent())
            n_code_fns = len(visible_children) - n_agent_fns
            if n_code_fns:
                parts.append(f"{n_code_fns} CodeFn")
            if n_agent_fns:
                parts.append(f"{n_agent_fns} AgentFn")
        if not is_agent and inputs:
            args = _format_args(inputs, max_len=80, per_val_len=40, input_texts=input_texts)
            if args:
                parts.append(args)
        preview_value = nv.outputs
        if is_agent and nv.state is NodeState.Success:
            preview_value = next(
                (part.text for part in reversed(nv.transcript) if isinstance(part, ModelTextPart)),
                nv.outputs,
            )
        if nv.state is NodeState.Success and preview_value is not None:
            preview = _short_repr(
                preview_value, 50,
                fallback_text=outcome.text if outcome is not None else None,
            )
            parts.append(f"=> {preview}")
        elif _has_error(nv):
            error_text = outcome.text if outcome is not None else str(nv.exception)
            parts.append(
                f"{_color('!!', fg='red', bold=True)} "
                f"{_short_repr(error_text, 50)}"
            )
        elif nv.state is NodeState.Canceled and nv.exception is not None:
            error_text = outcome.text if outcome is not None else str(nv.exception)
            parts.append(
                f"{_color('CANCEL', fg='yellow', bold=True)} "
                f"{_short_repr(error_text, 50)}"
            )
        return parts

    @staticmethod
    def _build_expanded_inline(nv: NodeView) -> str:
        """Return inline suffix for an expanded code-function node."""
        if _has_output(nv):
            return f" {_color('=>', dim=True)} {_short_repr(nv.outputs, 50)}"
        if _has_error(nv):
            return (
                f" {_color('!!', fg='red', bold=True)} "
                f"{_short_repr(str(nv.exception), 50)}"
            )
        return ""

    # ── Content wrapping helper ───────────────────────────────────────────

    def _append_content(
        self,
        raw_text: str,
        prefix: str,
        lines: list[str],
        infos: list[LineInfo],
        *,
        fg: str | None = None,
        dim: bool = False,
        bold: bool = False,
        anchors: tuple[str, ...] = (),
        copy_text: str | None = None,
    ) -> None:
        """Append a content line, wrapping to fit within the terminal width.

        *raw_text* is the plain (un-styled) text.  *prefix* is the tree
        structure prefix (may contain ANSI codes).  The text is broken into
        chunks that fit within `self._cols` visible characters and each
        chunk is emitted as a separate display line with the same prefix and
        styling.
        """
        raw_text = raw_text.expandtabs(8)
        # Reserve room for a wide glyph even when deep indentation fills the
        # pane. Otherwise every wrapped content row would lose its payload.
        prefix = _crop_line(prefix, max(0, self._cols - min(2, self._cols)))
        avail = max(1, self._cols - _visible_len(prefix))
        for chunk in _wrap_line(raw_text, avail):
            lines.append(f"{prefix}{_color(chunk, fg=fg, dim=dim, bold=bold)}")
            infos.append(LineInfo(anchors=anchors, copy_text=copy_text))

    # ── Shared detail-rendering helpers ───────────────────────────────────

    def _emit_content_block(
        self,
        text_lines: list[str],
        prefix: str,
        lines: list[str],
        infos: list[LineInfo],
        *,
        max_lines: int | None = None,
        fg: str | None = None,
        dim: bool = False,
        anchors: tuple[str, ...] = (),
        copy_text: str | None = None,
    ) -> None:
        """Emit a block of text lines with optional truncation."""
        emitted = text_lines if max_lines is None else text_lines[:max_lines]
        for tl in emitted:
            self._append_content(
                tl, prefix, lines, infos, fg=fg, dim=dim,
                anchors=anchors, copy_text=copy_text,
            )
        if max_lines is not None and len(text_lines) > max_lines:
            lines.append(
                f"{prefix}{_color(f'... ({len(text_lines)} lines total)', dim=True)}"
            )
            infos.append(LineInfo(anchors=anchors, copy_text=copy_text))

    def _emit_rendered_block(
        self,
        rendered_lines: list[_RenderedBlockLine],
        prefix: str,
        lines: list[str],
        infos: list[LineInfo],
        *,
        anchors: tuple[str, ...] = (),
        copy_text: str | None = None,
    ) -> None:
        for rendered_line in rendered_lines:
            if rendered_line.styled_text is not None:
                avail = max(1, self._cols - _visible_len(prefix))
                for styled_text in _wrap_line(rendered_line.styled_text, avail):
                    lines.append(f"{prefix}{styled_text}")
                    infos.append(LineInfo(anchors=anchors, copy_text=copy_text))
                continue
            self._append_content(
                rendered_line.text,
                prefix,
                lines,
                infos,
                fg=rendered_line.fg,
                dim=rendered_line.dim,
                bold=rendered_line.bold,
                anchors=anchors,
                copy_text=copy_text,
            )

    def _emit_kv_pairs(
        self,
        inputs: dict[str, Any],
        input_texts: Mapping[str, str | None],
        header_prefix: str,
        value_prefix: str,
        lines: list[str],
        infos: list[LineInfo],
        *,
        max_lines: int | None = None,
        anchors: tuple[str, ...] = (),
    ) -> None:
        """Emit key-value pairs, using multi-line display for long values."""
        for k, v in inputs.items():
            val_str = input_texts[k]
            if val_str is None:
                lines.append(
                    f"{header_prefix}{_color(ARGS_GLYPH + ' ' + k + ': ', fg='cyan')}"
                    f"{_color(_short_repr(v, 100), dim=True)}"
                )
                infos.append(LineInfo(anchors=anchors))
                continue
            val_lines = val_str.splitlines()
            if len(val_lines) > 1 or len(val_str) > 100:
                lines.append(
                    f"{header_prefix}{_color(ARGS_GLYPH + ' ' + k + ':', fg='cyan')}"
                )
                infos.append(LineInfo(anchors=anchors, copy_text=val_str))
                self._emit_content_block(
                    val_lines,
                    value_prefix,
                    lines,
                    infos,
                    max_lines=max_lines,
                    dim=True,
                    anchors=anchors,
                    copy_text=val_str,
                )
            else:
                lines.append(
                    f"{header_prefix}"
                    f"{_color(ARGS_GLYPH + ' ' + k + ': ', fg='cyan')}"
                    f"{_color(val_str, dim=True)}"
                )
                infos.append(LineInfo(anchors=anchors, copy_text=val_str))

    def _preview_for_header(
        self,
        text: str,
        header_prefix: str,
        header_plain: str,
    ) -> str:
        max_len = max(20, self._cols - _visible_len(header_prefix) - _visible_len(header_plain) - 4)
        return _preview_text(text, max_len)

    def _preview_for_rendered_lines(
        self,
        rendered_lines: list[_RenderedBlockLine],
        header_prefix: str,
        header_plain: str,
    ) -> str:
        for rendered_line in rendered_lines:
            preview = self._preview_for_header(
                rendered_line.text,
                header_prefix,
                header_plain,
            )
            if preview:
                return preview
        return ""

    def _emit_text_part(
        self,
        *,
        key: str,
        title: str,
        glyph: str,
        text: str,
        detail_prefix: str,
        content_prefix: str,
        lines: list[str],
        infos: list[LineInfo],
        fg: str | None = None,
        dim: bool = False,
        title_bold: bool = False,
        neutral_indicator: bool = False,
        content_fg: str | None = None,
        content_dim: bool = True,
        show_char_count: bool = True,
        rendered_lines: list[_RenderedBlockLine] | None = None,
        copy_text: str | None = None,
        source_key: str | None = None,
    ) -> None:
        copy_text = text if copy_text is None else copy_text
        anchors = (key,) if source_key is None or source_key == key else (key, source_key)
        collapsed = self._is_collapsed(key, default=True)
        indicator = FOLD if collapsed else UNFOLD
        char_count = f" ({len(text):,} chars)" if show_char_count else ""
        header_plain = f"{indicator} {glyph} {title}{char_count}"
        styled_indicator = _color(
            indicator,
            fg=None if neutral_indicator else fg,
            dim=True if neutral_indicator else dim,
        )
        label = (
            f"{detail_prefix}{styled_indicator} {_color(f'{glyph} ', fg=fg, dim=dim)}"
            f"{_color(f'{title}{char_count}', fg=fg, dim=dim, bold=title_bold)}"
        )
        if collapsed:
            preview = (
                self._preview_for_rendered_lines(
                    rendered_lines,
                    detail_prefix,
                    header_plain,
                )
                if rendered_lines is not None
                else self._preview_for_header(text, detail_prefix, header_plain)
            )
            if preview:
                label += f" {_color(preview, fg=content_fg, dim=content_dim)}"
        lines.append(label)
        infos.append(
            LineInfo(
                key=key,
                expandable=True,
                default_collapsed=True,
                toggle_col=_visible_index_of_any(label, {FOLD, UNFOLD}),
                anchors=anchors,
                copy_text=copy_text,
            )
        )
        if not collapsed:
            if rendered_lines is None:
                block = text.splitlines() or [""]
                self._emit_content_block(
                    block,
                    content_prefix,
                    lines,
                    infos,
                    max_lines=None,
                    fg=content_fg,
                    dim=content_dim,
                    anchors=anchors,
                    copy_text=copy_text,
                )
            else:
                self._emit_rendered_block(
                    rendered_lines,
                    content_prefix,
                    lines,
                    infos,
                    anchors=anchors,
                    copy_text=copy_text,
                )

    def _emit_value_part(
        self,
        *,
        key: str,
        title: str,
        glyph: str,
        text: str,
        detail_prefix: str,
        content_prefix: str,
        lines: list[str],
        infos: list[LineInfo],
        fg: str | None = None,
        rendered_lines: list[_RenderedBlockLine] | None = None,
    ) -> None:
        collapsed = self._is_collapsed(key, default=True)
        indicator = FOLD if collapsed else UNFOLD
        n_chars = len(text)
        header_plain = f"{indicator} {glyph} {title} ({n_chars:,} chars)"
        line = f"{detail_prefix}{_color(header_plain, fg=fg)}"
        if collapsed:
            preview = (
                self._preview_for_rendered_lines(
                    rendered_lines,
                    detail_prefix,
                    header_plain,
                )
                if rendered_lines is not None
                else self._preview_for_header(text, detail_prefix, header_plain)
            )
            if preview:
                line += f" {_color(preview, dim=True)}"
        lines.append(line)
        infos.append(
            LineInfo(
                key=key,
                expandable=True,
                default_collapsed=True,
                toggle_col=_visible_index_of_any(line, {FOLD, UNFOLD}),
                anchors=(key,),
                copy_text=text,
            )
        )
        if not collapsed:
            if rendered_lines is None:
                self._emit_content_block(
                    text.splitlines() or [""],
                    content_prefix,
                    lines,
                    infos,
                    max_lines=None,
                    dim=True,
                    anchors=(key,),
                    copy_text=text,
                )
            else:
                self._emit_rendered_block(
                    rendered_lines,
                    content_prefix,
                    lines,
                    infos,
                    anchors=(key,),
                    copy_text=text,
                )

    def _emit_synthetic_function_row(
        self,
        *,
        node_id: int,
        invocation_id: str,
        function_name: str,
        args: dict[str, Any] | None,
        result_part: ToolResultPart | None,
        detail_prefix: str,
        content_prefix: str,
        lines: list[str],
        infos: list[LineInfo],
    ) -> None:
        key = f"fncall:{node_id}:{invocation_id}"
        input_texts = _argument_texts(args or {})
        result_text = None
        try:
            if result_part is not None:
                result_text = _output_text(result_part.outputs)
            copy_text = _function_copy_text(
                input_texts,
                result_text,
                outcome_label="error" if result_part is not None and result_part.is_error else "result",
            )
        except Exception:
            copy_text = None
        collapsed = self._is_collapsed(key, default=True)
        indicator = FOLD if collapsed else UNFOLD

        if result_part is None:
            status = "pending"
            status_fg = "yellow"
        elif result_part.is_error:
            status = "failed"
            status_fg = "red"
        else:
            status = "completed"
            status_fg = "green"

        args_preview = _format_args(args or {}, max_len=90, per_val_len=40, input_texts=input_texts)
        suffix = f" ({args_preview})" if args_preview else ""
        if result_part is None:
            result_preview = ""
        else:
            marker = (
                _color('!!', fg='red', bold=True) if result_part.is_error
                else _color('=>', dim=True)
            )
            preview = _short_repr(result_part.outputs, 60, fallback_text=result_text)
            result_preview = f" {marker} {preview}"

        header = f"{indicator} {FUNCTION_GLYPH} {function_name} [{status}]{suffix}{result_preview}"
        line = f"{detail_prefix}{_color(header, fg=status_fg)}"
        lines.append(line)
        infos.append(
            LineInfo(
                key=key,
                expandable=True,
                default_collapsed=True,
                toggle_col=_visible_index_of_any(line, {FOLD, UNFOLD}),
                anchors=(key,),
                copy_text=copy_text,
            )
        )

        if collapsed:
            return

        if args:
            self._emit_kv_pairs(
                args,
                input_texts,
                content_prefix,
                content_prefix + "  ",
                lines,
                infos,
                max_lines=None,
                anchors=(key,),
            )
        else:
            lines.append(f"{content_prefix}{_color('(no args)', dim=True)}")
            infos.append(LineInfo(anchors=(key,)))

        if result_part is None:
            lines.append(f"{content_prefix}{_color('waiting for function result...', fg='yellow')}")
            infos.append(LineInfo(anchors=(key,)))
            return

        label = "error" if result_part.is_error else "result"
        color = "red" if result_part.is_error else "green"
        if result_text is None:
            result_text = _output_text(result_part.outputs)
        lines.append(f"{content_prefix}{_color(f'{RESULT_GLYPH} {label}:', fg=color)}")
        infos.append(LineInfo(anchors=(key,), copy_text=result_text))
        self._emit_content_block(
            result_text.splitlines() or [""],
            content_prefix + "  ",
            lines,
            infos,
            max_lines=None,
            fg="red" if result_part.is_error else None,
            dim=not result_part.is_error,
            anchors=(key,),
            copy_text=result_text,
        )

    def _emit_intermediate_event(
        self,
        nv: NodeView,
        event_index: int,
        event: IntermediateEvent,
        detail_prefix: str,
        content_prefix: str,
        tick: int,
        rows: _SubtreeRows,
    ) -> None:
        lines, infos = rows.lines, rows.infos
        key = f"event:{nv.id}:{event_index}"
        if isinstance(event, Continuation):
            self._emit_thinking_slot(
                key=key, title="continuation", glyph="↪️", glyph_dim=False,
                detail_prefix=detail_prefix, content_prefix=content_prefix,
                lines=lines, infos=infos,
            )
            return
        if not isinstance(event, RetriableException):
            return

        try:
            text = str(event.exception)
        except Exception:
            # Observing a recovered failure must not break the execution tree.
            text = f"{type(event.exception).__name__} (message unavailable)"
        collapsed = self._is_collapsed(key, default=True)
        indicator = FOLD if collapsed else UNFOLD
        header = f"{indicator} {FUNCTION_GLYPH} {type(event.exception).__name__} | attempt {event.attempt} |"
        display_text = _exception_display_text(text)
        preview = self._preview_for_header(display_text, detail_prefix, header)
        header = f"{header} {preview}"
        available = max(1, self._cols - cell_len(_strip_ansi(detail_prefix)))
        if cell_len(header) > available:
            header = _strip_ansi(_crop_line(header, available - 1)) + "…"
        label = f"{detail_prefix}{_color(header, fg='red')}"
        lines.append(label)
        infos.append(LineInfo(
            key=key,
            expandable=True,
            default_collapsed=True,
            is_exception_target=True,
            toggle_col=_visible_index_of_any(label, {FOLD, UNFOLD}),
            anchors=(key,),
            copy_text=text,
        ))
        if not collapsed:
            self._emit_content_block(
                display_text.splitlines() or [""], content_prefix, lines, infos,
                max_lines=None, fg="red", anchors=(key,), copy_text=text,
            )

        if event.backoff_seconds is None or event.backoff_started_at is None:
            return
        duration = event.backoff_seconds
        deadline = event.backoff_started_at + duration
        status = ""
        if (
            nv.state is NodeState.Canceled
            and nv.ended_at is not None
            and nv.ended_at < deadline
        ):
            backoff_text = f"backoff canceled ({duration:.1f}s)"
        else:
            # A canceled snapshot fixes the wait's outcome even if the wall
            # clock changes before this historical row is rendered again.
            now = nv.ended_at if nv.state is NodeState.Canceled and nv.ended_at is not None else time.time()
            elapsed = max(0.0, now - event.backoff_started_at)
            backoff_text = f"backoff {min(elapsed, duration):.1f}s / {duration:.1f}s"
            if elapsed < duration:
                status = _SPINNER_FRAMES[tick % len(_SPINNER_FRAMES)]
                rows.has_live_rows = True
        self._emit_thinking_slot(
            key=f"{key}:backoff", title=backoff_text, glyph="🕒", glyph_dim=False, status=status,
            detail_prefix=detail_prefix, content_prefix=content_prefix,
            lines=lines, infos=infos,
        )

    def _emit_agent_details(
        self,
        nv: NodeView,
        outcome: _NodeOutcomeTarget | None,
        child_prefix: str,
        detail_prefix: str,
        content_prefix: str,
        tick: int,
        cancel_pending: bool,
        rows: _SubtreeRows,
        *,
        depth: int = 0,
    ) -> None:
        lines, infos = rows.lines, rows.infos
        if nv.usage:
            usage_text = self._format_usage(nv.usage)
            lines.append(f"{detail_prefix}{usage_text}")
            infos.append(LineInfo(anchors=(f"n:{nv.id}",), copy_text=_strip_ansi(usage_text)))

        tool_use_by_id: dict[str, ToolUsePart] = {}
        tool_result_by_id: dict[str, ToolResultPart] = {}
        for part in nv.transcript:
            if isinstance(part, ToolUsePart):
                tool_use_by_id.setdefault(part.tool_use_id, part)
            elif isinstance(part, ToolResultPart):
                tool_result_by_id[part.tool_use_id] = part

        render_entries: list[tuple[str, int, Any]] = []
        seen_invocation_ids: set[str] = set()
        events_by_part: dict[int, list[tuple[int, IntermediateEvent]]] = {}
        for event_index, event in enumerate(nv.intermediate_events):
            events_by_part.setdefault(event.position.part_index, []).append((event_index, event))
        for tx_idx, part in enumerate(nv.transcript):
            located_events = events_by_part.get(tx_idx, [])
            for event_index, event in located_events:
                if event.position.text_offset is None:
                    render_entries.append(("event", tx_idx, (event_index, event)))
            if isinstance(part, UserTextPart):
                render_entries.append(("user", tx_idx, part))
            elif isinstance(part, ModelTextPart):
                start = 0
                for event_index, event in located_events:
                    offset = event.position.text_offset
                    if offset is None:
                        continue
                    if offset > start:
                        render_entries.append(("model", tx_idx, (part, start, offset)))
                    render_entries.append(("event", tx_idx, (event_index, event)))
                    start = offset
                if start < len(part.text) or not part.text:
                    render_entries.append(("model", tx_idx, (part, start, len(part.text))))
            elif isinstance(part, ModelStatusPart):
                render_entries.append(("status", tx_idx, part))
            elif isinstance(part, ThinkingBlockPart):
                # Collapse adjacent empty thinking rows, keeping any available content.
                if (
                    tx_idx > 0 and isinstance(nv.transcript[tx_idx - 1], ThinkingBlockPart)
                    and render_entries and render_entries[-1][0] == "thinking"
                ):
                    if not part.content:
                        continue
                    if not render_entries[-1][2].content:
                        render_entries.pop()
                render_entries.append(("thinking", tx_idx, part))
            elif isinstance(part, ToolUsePart):
                if part.tool_use_id in seen_invocation_ids:
                    continue
                seen_invocation_ids.add(part.tool_use_id)
                render_entries.append(("call", tx_idx, part))
            elif isinstance(part, ToolResultPart):
                if part.tool_use_id in seen_invocation_ids:
                    continue
                seen_invocation_ids.add(part.tool_use_id)
                render_entries.append(("call_result_only", tx_idx, part))

        for event_index, event in events_by_part.get(len(nv.transcript), []):
            render_entries.append(("event", len(nv.transcript), (event_index, event)))

        visible_children = self._visible_children(nv)
        rendered_child_ids: set[int] = set()
        for child in visible_children:
            if child.tool_use_id and child.tool_use_id in seen_invocation_ids:
                continue
            render_entries.append(("child_only", len(nv.transcript), child))

        last_model_text_idx = next(
            (idx for idx in range(len(nv.transcript) - 1, -1, -1)
             if isinstance(nv.transcript[idx], ModelTextPart)),
            None,
        )
        has_model_text = last_model_text_idx is not None
        has_error_outcome = _has_error(nv) or (
            nv.state is NodeState.Canceled and nv.exception is not None
        )
        has_trailing_output = has_error_outcome or (_has_output(nv) and not has_model_text)

        for idx, (kind, tx_idx, payload) in enumerate(render_entries):
            is_last_item = (idx == len(render_entries) - 1) and not has_trailing_output

            if kind == "event":
                event_index, event = payload
                self._emit_intermediate_event(
                    nv, event_index, event, detail_prefix, content_prefix, tick, rows,
                )
                continue

            if kind == "user":
                part = payload
                assert isinstance(part, UserTextPart)
                self._emit_text_part(
                    key=f"tp:{nv.id}:{tx_idx}:user",
                    title="user",
                    glyph=USER_GLYPH,
                    text=part.text,
                    detail_prefix=detail_prefix,
                    content_prefix=content_prefix,
                    lines=lines,
                    infos=infos,
                    fg="blue",
                )
                continue

            if kind in ("model", "status"):
                if kind == "model":
                    part, start, end = payload
                else:
                    part, start, end = payload, 0, len(payload.text)
                assert isinstance(part, (ModelTextPart, ModelStatusPart))
                is_fragment = start != 0 or end != len(part.text)
                source_key = f"tp:{nv.id}:{tx_idx}:{kind}"
                model_key = source_key if start == 0 else f"{source_key}:{start}"
                # Match final-result selection: only the last text of a successful
                # node is labeled as its result; status updates remain statuses.
                is_final_text = (
                    kind == "model"
                    and nv.state is NodeState.Success
                    and tx_idx == last_model_text_idx
                    and end == len(part.text)
                )
                self._emit_text_part(
                    key=model_key,
                    title="status" if kind == "status" else ("result" if is_final_text else "text"),
                    glyph=RESULT_GLYPH if is_final_text else TEXT_GLYPH,
                    text=part.text[start:end],
                    copy_text=part.text,
                    source_key=source_key,
                    detail_prefix=detail_prefix,
                    content_prefix=content_prefix,
                    lines=lines,
                    infos=infos,
                    fg="green" if is_final_text else "steel_blue",
                    title_bold=not is_final_text,
                    neutral_indicator=not is_final_text,
                    content_fg=None if is_final_text else "steel_blue",
                    content_dim=True,
                    show_char_count=is_final_text,
                    rendered_lines=None if is_fragment else self._rendered_root_result_lines_locked(
                        nv,
                        outcome,
                        model_key,
                        content_prefix,
                    ),
                )
                continue

            if kind == "thinking":
                part = payload
                assert isinstance(part, ThinkingBlockPart)
                self._emit_thinking_slot(
                    part,
                    key=f"tp:{nv.id}:{tx_idx}:thinking",
                    detail_prefix=detail_prefix,
                    content_prefix=content_prefix,
                    lines=lines,
                    infos=infos,
                )
                continue

            if kind == "child_only":
                child = payload
                assert isinstance(child, NodeView)
                rows.has_repeated_nodes |= child.id in rendered_child_ids
                rendered_child_ids.add(child.id)
                rows.append_subtree(self._build_node(
                    child,
                    child_prefix,
                    is_last_item,
                    tick,
                    cancel_pending,
                    depth=depth + 1,
                    parent_provider=nv.provider,
                ))
                continue

            if kind == "call":
                part = payload
                assert isinstance(part, ToolUsePart)
                tool_use_id = part.tool_use_id
                tool_name = part.tool_name
                child_view = nv.transcript_child_map.get(id(part))
            else:
                part = payload
                assert isinstance(part, ToolResultPart)
                tool_use_id = part.tool_use_id
                tool_name = part.tool_name
                child_view = nv.transcript_child_map.get(id(part))

            use_part = tool_use_by_id.get(tool_use_id)
            result_part = tool_result_by_id.get(tool_use_id)
            if child_view is None and use_part is not None:
                child_view = nv.transcript_child_map.get(id(use_part))
            if child_view is None and result_part is not None:
                child_view = nv.transcript_child_map.get(id(result_part))

            if child_view is not None:
                rows.has_repeated_nodes |= child_view.id in rendered_child_ids
                rendered_child_ids.add(child_view.id)
                rows.append_subtree(self._build_node(
                    child_view,
                    child_prefix,
                    is_last_item,
                    tick,
                    cancel_pending,
                    depth=depth + 1,
                    anchors=(f"fncall:{nv.id}:{tool_use_id}",),
                    invocation_args=use_part.args if use_part is not None else None,
                    parent_provider=nv.provider,
                ))
                continue

            if kind == "call":
                assert isinstance(part, ToolUsePart)
                args = dict(part.args)
                tool_name = part.tool_name
            elif use_part is not None:
                args = dict(use_part.args)
                tool_name = use_part.tool_name
            else:
                args = {}

            self._emit_synthetic_function_row(
                node_id=nv.id,
                invocation_id=tool_use_id,
                function_name=tool_name,
                args=args,
                result_part=result_part,
                detail_prefix=detail_prefix,
                content_prefix=content_prefix,
                lines=lines,
                infos=infos,
            )

        orphan_children = [child for child in visible_children if child.id not in rendered_child_ids]
        for orphan_idx, child in enumerate(orphan_children):
            rows.append_subtree(self._build_node(
                child,
                child_prefix,
                (orphan_idx == len(orphan_children) - 1) and not has_trailing_output,
                tick,
                cancel_pending,
                depth=depth + 1,
                parent_provider=nv.provider,
            ))

        if _has_output(nv) and not has_model_text:
            result_key = f"ao:{nv.id}"
            result_text = outcome.text if outcome is not None else _output_text(nv.outputs)
            self._emit_text_part(
                key=result_key,
                title="result",
                glyph=RESULT_GLYPH,
                text=result_text,
                detail_prefix=detail_prefix,
                content_prefix=content_prefix,
                lines=lines,
                infos=infos,
                fg="green",
                rendered_lines=self._rendered_root_result_lines_locked(
                    nv,
                    outcome,
                    result_key,
                    content_prefix,
                ),
            )
        elif has_error_outcome:
            self._emit_error_block(
                nv,
                outcome,
                detail_prefix,
                content_prefix,
                lines,
                infos,
                anchors=(f"ae:{nv.id}",),
            )

    def _emit_arguments(
        self,
        nv: NodeView,
        inputs: Mapping[str, Any],
        input_texts: Mapping[str, str | None],
        detail_prefix: str,
        content_prefix: str,
        lines: list[str],
        infos: list[LineInfo],
    ) -> None:
        prefix = "aa" if nv.fn.is_agent() else "ca"
        for arg_name, arg_value in inputs.items():
            key = f"{prefix}:{nv.id}:{arg_name}"
            text = input_texts[arg_name]
            if text is None:
                lines.append(
                    f"{detail_prefix}{_color(ARGS_GLYPH + ' ' + arg_name + ': ', fg='cyan')}"
                    f"{_color(_short_repr(arg_value, 100), dim=True)}"
                )
                infos.append(LineInfo(key=key, anchors=(key,)))
                continue
            self._emit_value_part(
                key=key,
                title=arg_name,
                glyph=ARGS_GLYPH,
                text=text,
                detail_prefix=detail_prefix,
                content_prefix=content_prefix,
                lines=lines,
                infos=infos,
                fg="cyan",
            )

    def _emit_code_details(
        self,
        nv: NodeView,
        outcome: _NodeOutcomeTarget | None,
        detail_prefix: str,
        content_prefix: str,
        lines: list[str],
        infos: list[LineInfo],
    ) -> None:
        """Emit the expanded result or exception for a code function."""
        if _has_output(nv):
            result_key = f"cr:{nv.id}"
            result_text = outcome.text if outcome is not None else _output_text(nv.outputs)
            self._emit_value_part(
                key=result_key,
                title="result",
                glyph=RESULT_GLYPH,
                text=result_text,
                detail_prefix=detail_prefix,
                content_prefix=content_prefix,
                lines=lines,
                infos=infos,
                fg="green",
                rendered_lines=self._rendered_root_result_lines_locked(
                    nv,
                    outcome,
                    result_key,
                    content_prefix,
                ),
            )
        elif _has_error(nv) or (nv.state is NodeState.Canceled and nv.exception is not None):
            self._emit_error_block(
                nv,
                outcome,
                detail_prefix,
                content_prefix,
                lines,
                infos,
                anchors=(f"ce:{nv.id}",),
            )

    def _emit_error_block(
        self,
        nv: NodeView,
        outcome: _NodeOutcomeTarget | None,
        detail_prefix: str,
        content_prefix: str,
        lines: list[str],
        infos: list[LineInfo],
        *,
        anchors: tuple[str, ...] = (),
    ) -> None:
        is_cancel = nv.state is NodeState.Canceled
        label = "canceled" if is_cancel else "error"
        color = "yellow" if is_cancel else "red"
        text = outcome.text if outcome is not None else (
            str(nv.exception) if nv.exception is not None else None
        )
        key = f"{'ae' if nv.fn.is_agent() else 'ce'}:{nv.id}"
        collapsed = self._is_collapsed(key, default=False)
        indicator = FOLD if collapsed else UNFOLD
        line = f"{detail_prefix}{_color(f'{indicator} {label}:', fg=color, bold=True)}"
        lines.append(line)
        infos.append(LineInfo(
            key=key, expandable=True,
            toggle_col=_visible_index_of_any(line, {FOLD, UNFOLD}),
            anchors=anchors, copy_text=text,
            is_exception_target=nv.fn.is_agent() and _has_error(nv),
        ))
        if collapsed:
            return
        self._emit_content_block(
            _exception_display_text(text).splitlines() if text is not None else [""],
            content_prefix,
            lines,
            infos,
            max_lines=None,
            fg=color,
            anchors=anchors,
            copy_text=text,
        )

    def _emit_thinking_slot(
        self,
        part: ThinkingBlockPart | None = None,
        *,
        key: str,
        detail_prefix: str,
        content_prefix: str,
        lines: list[str],
        infos: list[LineInfo],
        title: str = "thinking",
        glyph: str = THINKING,
        glyph_dim: bool = True,
        status: str = "",
    ) -> None:
        collapsed = self._is_collapsed(key, default=True)
        # Redacted content may itself be ciphertext. Signatures are never text.
        copy_text = part.content if part is not None and not part.redacted and part.content else None

        # Character count
        n_chars = len(copy_text) if copy_text else 0
        char_info = f" ({n_chars:,} chars)" if n_chars else ""

        indicator = FOLD if collapsed else UNFOLD

        preview_part = ""
        if collapsed:
            preview = _preview_text(copy_text or "", 60)
            preview_part = f": {preview}" if preview else ""
        # Reserve the same glyph width for thinking, continuation, and backoff.
        glyph_slot = glyph + " " * max(0, cell_len(THINKING) - cell_len(glyph))
        text = (
            f"{_color(indicator, dim=True)} "
            f"{_color(glyph_slot, dim=glyph_dim)} "
            f"{_color(f'{title}{preview_part}{char_info}', dim=True)}"
        )

        # Details already reserve the two columns preceding the fold arrow.
        if status:
            detail_prefix = f"{detail_prefix[:-2]}{_color(status, fg='cyan', bold=True)} "
        line = f"{detail_prefix}{text}"
        lines.append(line)
        infos.append(
            LineInfo(
                key=key,
                expandable=True,
                default_collapsed=True,
                toggle_col=_visible_index_of_any(line, {FOLD, UNFOLD}),
                anchors=(key,),
                copy_text=copy_text,
            )
        )

        if not collapsed and copy_text is not None:
            self._emit_content_block(
                copy_text.splitlines(),
                content_prefix,
                lines,
                infos,
                max_lines=None,
                dim=True,
                anchors=(key,),
                copy_text=copy_text,
            )

    # ── Token usage formatting ────────────────────────────────────────────

    @staticmethod
    def _format_usage(u: Any) -> str:
        in_fields = [f"cache_read={u.input_tokens_cache_read}"]
        if u.input_tokens_cache_write is not None:
            in_fields.append(f"cache_write={u.input_tokens_cache_write}")
        in_fields.append(f"regular={u.input_tokens_regular}")
        in_fields.append(f"total={u.input_tokens_total}")

        out_fields: list[str] = []
        if u.output_tokens_reasoning is not None:
            out_fields.append(f"reasoning={u.output_tokens_reasoning}")
        if u.output_tokens_text is not None:
            out_fields.append(f"text={u.output_tokens_text}")
        out_fields.append(f"total={u.output_tokens_total}")

        segs = [
            _color(f"In: {{{', '.join(in_fields)}}}", fg="cyan", bold=True),
            _color(f"Out: {{{', '.join(out_fields)}}}", fg="magenta", bold=True),
        ]

        ctx_total = u.context_window_in + u.context_window_out
        if ctx_total:
            ctx_fields = [
                f"in={u.context_window_in}",
                f"out={u.context_window_out}",
                f"total={ctx_total}",
            ]
            segs.append(
                _color(f"Ctx: {{{', '.join(ctx_fields)}}}", fg="orange", bold=True)
            )

        return ", ".join(segs)

    @staticmethod
    def _provider_model_abbrev(provider: Provider) -> str:
        model_name = ModelNames[provider].replace(".", "-")
        return "".join(part[0] for part in model_name.split("-") if part)

    @staticmethod
    def _format_tokens_in_k(value: int, *, decimals: int) -> str:
        if decimals == 0:
            return f"{(value + 500) // 1000}k"

        scale = 10**decimals
        rounded = (value * scale + 500) // 1000
        whole, frac = divmod(rounded, scale)
        return f"{whole}.{frac:0{decimals}d}k"

    @staticmethod
    def _format_token_bill_fields(bill: TokenBill) -> str:
        fields: list[str] = []
        if bill.input_tokens_cache_read:
            fields.append(f"CR:{ConsoleRender._format_tokens_in_k(bill.input_tokens_cache_read, decimals=0)}")
        if bill.input_tokens_cache_write:
            fields.append(
                f"CW:{ConsoleRender._format_tokens_in_k(bill.input_tokens_cache_write, decimals=0)}"
            )
        if bill.input_tokens_regular:
            fields.append(f"Reg:{ConsoleRender._format_tokens_in_k(bill.input_tokens_regular, decimals=0)}")
        if bill.output_tokens_total:
            fields.append(f"Out:{ConsoleRender._format_tokens_in_k(bill.output_tokens_total, decimals=1)}")
        return " ".join(fields)

    @classmethod
    def _format_total_token_bill(
        cls,
        bills: Mapping[Provider, TokenBill],
    ) -> str:
        rendered: list[str] = []
        for provider, bill in bills.items():
            fields = cls._format_token_bill_fields(bill)
            if not fields:
                continue
            rendered.append(f"{cls._provider_model_abbrev(provider)}[{fields}]")
        return "  ".join(rendered)

    # ── Viewport rendering ────────────────────────────────────────────────

    def _render_viewport(
        self,
        *,
        rows: int,
        cols: int,
    ) -> str:
        rows = max(1, rows)
        cols = max(1, cols)
        tree_rows = max(1, rows)
        self._tree_rows = tree_rows

        # Adjust scroll to keep cursor visible
        if self._cursor < self._scroll_offset:
            self._scroll_offset = self._cursor
        elif self._cursor >= self._scroll_offset + tree_rows:
            self._scroll_offset = self._cursor - tree_rows + 1
        self._scroll_offset = max(0, self._scroll_offset)

        output: list[str] = []
        end = min(self._scroll_offset + tree_rows, len(self._lines))
        for i in range(self._scroll_offset, end):
            line = _crop_line(self._lines[i], cols)
            if i == self._cursor:
                line = _highlight_line(line, cols)
            if _visible_len(line) < cols:
                line = line + " " * (cols - _visible_len(line))
            output.append(line)

        # Pad to fill viewport
        while len(output) < tree_rows:
            output.append(" " * cols)

        return "\n".join(output)


    def _tick(self) -> int:
        return int((time.monotonic() - self._t0) * self.spinner_hz)

    def run(
        self,
        node: Node,
    ) -> None:
        """Run the standard interactive console session for *node*."""
        from ._controllers import SingleTreeConsoleController
        from ._driver import ConsoleSessionDriver

        if node.cancel_event is None:
            raise ValueError(
                "ConsoleRender.run(node) requires the node to have a cancel_event. "
                "Pass cancel_event=... when invoking the top-level function."
            )

        driver = ConsoleSessionDriver(spinner_hz=self.spinner_hz)
        controller = SingleTreeConsoleController(self, node)
        driver.run(controller)
