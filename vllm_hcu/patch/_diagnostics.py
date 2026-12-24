# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Keep import identifiers intact and normalize only HCU diagnostics."""

import builtins
import copy
import importlib
import linecache
import re
import sys
import threading
import traceback
import weakref
from concurrent.futures import CancelledError as FutureCancelledError
from configparser import Error as ConfigError
from itertools import islice
from json import JSONDecodeError
from pathlib import PosixPath, PurePosixPath, PureWindowsPath, WindowsPath
from types import ModuleType, TracebackType
from zipimport import ZipImportError

_BACKEND = re.compile(
    # Keep device indices and exception suffixes when masking a leading backend label.
    r"(?<![a-z0-9])(?:lib)?(?:a[_.-]?m[_.-]?d(?:hip64|smi|gpu)?|d[_.-]?c[_.-]?u)",
    re.IGNORECASE,
)


def display_path(value: object) -> str:
    try:
        text = str(value)
    except Exception:
        text = "<unprintable diagnostic>"
    return _BACKEND.sub("<backend>", text)


def _display_arg(value: object) -> object:
    # Paths and nested containers can expose names via repr as well as str.
    # Render only affected arguments, without changing the caller's objects.
    if isinstance(value, str):
        return display_path(value)
    if _BACKEND.search(str(value)) or _BACKEND.search(repr(value)):
        return display_path(value)
    return value


def _unsafe_type(exc: BaseException) -> bool:
    # Tracebacks display the fully qualified type even for a neutral message.
    cls = type(exc)
    return bool(_BACKEND.search(f"{cls.__module__}.{cls.__qualname__}"))


def _async_cancelled_type():
    # Discovery must not import asyncio just to classify an exception.
    return getattr(sys.modules.get("asyncio.exceptions"), "CancelledError", ())


def _compatible_error(exc: BaseException) -> BaseException:
    # Custom constructors may require state not present in args. Keep a
    # catchable built-in category without running another custom constructor.
    message = display_path(exc)
    cancelled = _async_cancelled_type()
    if isinstance(exc, cancelled):
        return cancelled(message)
    for cls in type(exc).__mro__:
        if cls is Exception:
            break
        if cls.__module__ == "builtins" and getattr(builtins, cls.__name__, None) is cls:
            try:
                return cls(message)
            except (TypeError, ValueError):
                continue
    if not isinstance(exc, Exception):
        return BaseException(message)
    return RuntimeError(message)


# augment_exc_message reads these even on a non-Dynamo inner exception.
_DYNAMO_DETAILS = ("minifier_path", "buck_command", "record_filename")
_STABLE_DETAILS = (str, PosixPath, WindowsPath, PurePosixPath, PureWindowsPath)


def _display_detail(value: object) -> object:
    """Keep usable paths and freeze third-party formatting before Dynamo logs it."""
    if value is None:
        return None
    try:
        text = format(value)
    except Exception:
        return "<unprintable diagnostic>"
    if _BACKEND.search(text):
        return display_path(text)
    if type(value) in _STABLE_DETAILS:
        return value
    return text


class _Cleanup:
    """Share rendered fields across branches, but keep cycle detection local."""

    def __init__(self, parent: "_Cleanup | None" = None) -> None:
        self.ancestors: set[int] = set() if parent is None else parent.ancestors.copy()
        self.details: dict[tuple[int, str], object] = {} if parent is None else parent.details

    def detail(self, exc: BaseException, key: str) -> object:
        token = (id(exc), key)
        if token not in self.details:
            self.details[token] = _display_detail(vars(exc)[key])
        return self.details[token]


def _copy_error(exc: BaseException, state: _Cleanup) -> BaseException:
    """Rebuild each visible exception with safe frames and sanitized notes."""
    try:
        error = _rebuild_error(exc, state)
        if _unsafe_type(error) or _BACKEND.search(str(error)):
            error = _compatible_error(exc)
    except Exception:
        # Third-party constructors need not accept the original exception args.
        error = _compatible_error(exc)
    for key in _DYNAMO_DETAILS:
        if key in vars(exc):
            vars(error)[key] = state.detail(exc, key)
    if hasattr(BaseException, "add_note"):
        try:
            notes = tuple(getattr(exc, "__notes__", ()))
        except Exception:
            notes = ()
        for note in notes:
            if isinstance(note, str):
                BaseException.add_note(error, display_path(note))
    # Copy each link separately. Reusing a traceback tail would also
    # restore any excluded frames after the last safe call site.
    frames = []
    frame = exc.__traceback__
    while frame is not None:
        if not _unsafe_frame(frame):
            frames.append(frame)
        frame = frame.tb_next
    for frame in reversed(frames):
        error.__traceback__ = TracebackType(
            error.__traceback__, frame.tb_frame, frame.tb_lasti, frame.tb_lineno
        )
    return error


def _syntax_column(text: str, column: int | None, *, end: bool = False) -> int | None:
    """Map one-based columns, including the exclusive end, to the displayed line."""
    if column is None or column <= 0:
        return column
    index = column - 1
    shift = 0
    for match in _BACKEND.finditer(text):
        if index <= match.start():
            break
        width = len("<backend>")
        if index < match.end():
            return match.start() + shift + 1 + (width if end else 0)
        shift += width - len(match.group())
    return column + shift


def _copy_os_error(exc: OSError, state: _Cleanup) -> OSError:
    # Letting OSError(errno, ...) choose a subclass can turn an SSL code
    # into an unrelated filesystem error. Do not reopen or re-wrap HTTP
    # response streams by running a subclass constructor a second time.
    error = OSError.__new__(type(exc))
    # URLError exposes its underlying DNS/TLS failure through both
    # reason and args. Keep the same sanitized object in both locations.
    reason = vars(exc).get("reason")
    if isinstance(reason, BaseException):
        clean_reason = (
            safe_cause(reason, _state=state)
            if id(reason) not in state.ancestors else RuntimeError("cyclic network error")
        )
        error.reason = clean_reason
        error.args = tuple(clean_reason if arg is reason else _display_arg(arg) for arg in exc.args)
    else:
        error.args = tuple(_display_arg(arg) for arg in exc.args)
    for field in ("errno", "strerror", "filename", "filename2", "winerror", "characters_written"):
        value = getattr(exc, field, None)
        if value is not None:
            setattr(error, field, _display_arg(value))
    # Keep structured fields (HTTP status, headers, SSL verification code)
    # and share the response's existing closer. Notes are copied separately.
    for key, value in vars(exc).items():
        # Requests JSONDecodeError is also an OSError. The document is
        # input data indexed by pos, not part of the displayed diagnostic.
        if key == "doc" and hasattr(exc, "pos"):
            vars(error)[key] = value
        elif key != "__notes__" and not (key == "reason" and isinstance(reason, BaseException)):
            vars(error)[key] = display_path(value) if isinstance(value, str) else value
    return error


def _is_dynamo_error(exc: BaseException) -> bool:
    return any(cls.__module__ == "torch._dynamo.exc" for cls in type(exc).__mro__)


def _frame_line(frame: traceback.FrameSummary) -> str | None:
    # Reading a lazy line must not mutate the original or mask the failure.
    try:
        # On 3.13+ .line strips indentation and returns only the first
        # line. Read the same cached span that traceback will actually print.
        linecache.checkcache(frame.filename)
        snapshot = copy.copy(frame)
        if hasattr(type(frame), "_original_lines"):
            cached = snapshot._original_lines or ""
        else:
            cached = getattr(snapshot, "_original_line", snapshot.line) or ""
        # A formatter may re-read the whole span even when FrameSummary
        # only cached its first line. Inspect both sources before reuse.
        end = getattr(frame, "end_lineno", None)
        if frame.lineno and end and end > frame.lineno:
            lines = linecache.getlines(frame.filename)
            source = "".join(lines[frame.lineno - 1:end])
            if _BACKEND.search(source):
                return source
        return cached
    except Exception:
        # Force a detached frame so later rendering cannot retry an unsafe lookup.
        return None


def _display_stack(stack):
    """Dynamo formats real_stack separately from the exception traceback."""
    frames = []
    for frame in stack:
        if not isinstance(frame, traceback.FrameSummary):
            frames.append(frame)
            continue
        source = _frame_line(frame)
        line = source or ""
        cleaned = display_path(line)
        filename = display_path(frame.filename)
        end = getattr(frame, "end_lineno", None)
        if source is None or (cleaned != line and frame.lineno and end and end > frame.lineno):
            # Keep the location readable but prevent linecache from reopening
            # the unsanitized file. Never change the process-wide source cache.
            filename = f"<redacted: {filename}>"
        span = {}
        if sys.version_info >= (3, 11) and frame.lineno is not None:
            end = frame.end_lineno or frame.lineno
            # Changed text invalidates byte offsets. Never reference lines
            # missing from a partially cached or unavailable source span.
            lines = line.splitlines()
            last = end - frame.lineno
            # Older traceback versions only store and render the first line.
            if len(lines) == 1 and not hasattr(type(frame), "_original_lines"):
                last = 0
            if 0 <= last < len(lines):
                span["end_lineno"] = end
                if cleaned == line or (hasattr(type(frame), "_original_lines") and not (
                    _BACKEND.search(lines[0]) or _BACKEND.search(lines[last])
                )):
                    span.update(colno=frame.colno, end_colno=frame.end_colno)
        frames.append(traceback.FrameSummary(
            filename, frame.lineno, display_path(frame.name),
            lookup_line=False, line=cleaned, **span,
        ))
    return traceback.StackSummary.from_list(frames)


def _copy_structured_error(exc: BaseException) -> BaseException:
    # ConfigParser stores the rendered message separately from args, and
    # ParsingError accumulates (lineno, line) pairs after construction.
    # Inductor versions differ in whether cmd/output are retained.
    def clean(value):
        if isinstance(value, str):
            return display_path(value)
        if type(value) in (tuple, list):
            return type(value)(clean(item) for item in value)
        return value

    error = BaseException.__new__(type(exc), *clean(exc.args))
    for key, value in vars(exc).items():
        if key != "__notes__":
            vars(error)[key] = clean(value)
    return error


def _rebuild_error(exc: BaseException, state: _Cleanup) -> BaseException:
    if isinstance(exc, getattr(builtins, "BaseExceptionGroup", ())):
        children = [safe_cause(child, _state=state) for child in exc.exceptions]
        if not _unsafe_type(exc) and not _BACKEND.search(exc.message):
            return exc.derive(children)
        return builtins.BaseExceptionGroup(display_path(exc.message), children)
    kind = type(exc)
    # Do not import torch during plugin discovery.
    if (kind.__module__ == "configparser" and isinstance(exc, ConfigError)) or (
        kind.__module__ == "torch._inductor.exc"
        # These constructors require operator details absent from args, add
        # prefixes, or consult compiler settings. Copy the rendered error once.
        and kind.__name__ in (
            "CppCompileError", "CUDACompileError", "CppWrapperCodegenError",
            "InvalidCxxCompiler", "LoweringException", "MissingOperatorWithDecomp",
            "MissingOperatorWithoutDecomp",
        )
    ):
        return _copy_structured_error(exc)
    if isinstance(exc, _async_cancelled_type()):
        # A subclass may require keyword-only arguments absent from args.
        # Avoid rerunning its constructor or demoting cancellation to BaseException.
        if _unsafe_type(exc):
            return _compatible_error(exc)
        error = BaseException.__new__(type(exc), *(_display_arg(arg) for arg in exc.args))
        for key, value in vars(exc).items():
            if key != "__notes__":
                vars(error)[key] = display_path(value) if isinstance(value, str) else value
        return error
    if isinstance(exc, OSError) and not _unsafe_type(exc):
        return _copy_os_error(exc, state)
    # Dynamo constructors record statistics and may require arguments that
    # aren't in args. Avoid both __init__ and copy.copy's pickle constructor.
    # Do not import torch during plugin discovery.
    if not _unsafe_type(exc) and _is_dynamo_error(exc):
        error = BaseException.__new__(type(exc), *(_display_arg(arg) for arg in exc.args))
        for key, value in vars(exc).items():
            if key == "__notes__":
                continue
            if key == "real_stack" and value:
                value = _display_stack(value)
            elif key == "inner_exception" and isinstance(value, BaseException):
                if id(value) in state.ancestors:
                    value = RuntimeError("cyclic compiler failure")
                else:
                    value = safe_cause(value, _state=state)
            elif key == "innermost_user_frame_summary" and isinstance(value, traceback.FrameSummary):
                value = _display_stack([value])[0]
            elif key in ("msg", "message", "backend_name") and isinstance(value, str):
                value = display_path(value)
            vars(error)[key] = value
        return error
    # If only the traceback or a nested cause needs cleaning, preserve
    # application exception classes and fields that cannot be inferred from args.
    if not _unsafe_type(exc) and not isinstance(exc, (NameError, AttributeError, SyntaxError)):
        if not _BACKEND.search(str(exc)) and getattr(exc, "name_from", None) is None:
            try:
                clone = copy.copy(exc)
                if (
                    clone is not exc
                    and type(clone) is type(exc)
                    and clone.__dict__ is not exc.__dict__
                    and str(clone) == str(exc)
                ):
                    clone.__dict__.pop("__notes__", None)
                    clone.__traceback__ = clone.__cause__ = clone.__context__ = None
                    return clone
            except Exception:
                pass
    from importlib.metadata import PackageNotFoundError
    from subprocess import CalledProcessError, TimeoutExpired

    if isinstance(exc, PackageNotFoundError):
        return PackageNotFoundError(*(display_path(arg) for arg in exc.args))
    if isinstance(exc, (CalledProcessError, TimeoutExpired)):
        cmd = exc.cmd
        if isinstance(cmd, (list, tuple)):
            cmd = type(cmd)(_display_arg(arg) for arg in cmd)
        else:
            cmd = _display_arg(cmd)
        if isinstance(exc, TimeoutExpired):
            return TimeoutExpired(cmd, exc.timeout, output=exc.output, stderr=exc.stderr)
        return CalledProcessError(exc.returncode, cmd, output=exc.output, stderr=exc.stderr)
    # Keep the closest built-in category for backend-defined exceptions.
    if _unsafe_type(exc):
        kind = next(cls for cls in kind.__mro__ if cls.__module__ == "builtins")
    # Codec offsets index the original bytes or text. Replacing a label in
    # that payload changes the offending character (and can turn bytes into str).
    if not isinstance(exc, Exception):
        return kind(*(_display_arg(arg) for arg in exc.args))
    if isinstance(exc, (UnicodeDecodeError, UnicodeEncodeError)):
        return kind(display_path(exc.encoding), exc.object, exc.start, exc.end,
                    display_path(exc.reason))
    if isinstance(exc, UnicodeTranslateError):
        return kind(exc.object, exc.start, exc.end, display_path(exc.reason))
    if type(exc) is re.error:
        # Positions index the original str or bytes pattern. The constructor
        # appends location information, so sanitize only the raw message.
        return re.error(display_path(exc.msg), exc.pattern, exc.pos)
    if isinstance(exc, JSONDecodeError):
        # args only contains the rendered message. doc and pos determine
        # the exact line and column, including after a multibyte character.
        return JSONDecodeError(display_path(exc.msg), exc.doc, exc.pos)
    if isinstance(exc, SyntaxError):
        # The formatter prints the full source path and line, even when
        # str(exc) contains only the basename. Preserve the original span.
        message = display_path(exc.msg) if exc.msg is not None else None
        if exc.filename is None and exc.text is None and exc.lineno is None:
            error = kind(message)
        else:
            filename = display_path(exc.filename) if exc.filename is not None else None
            text = display_path(exc.text) if exc.text is not None else None
            offset, end_offset = exc.offset, exc.end_offset
            if exc.text and text != exc.text:
                offset = _syntax_column(exc.text, offset)
                if exc.end_lineno in (None, exc.lineno):
                    end_offset = _syntax_column(exc.text, end_offset, end=True)
            location = (filename, exc.lineno, offset, text, exc.end_lineno, end_offset)
            error = kind(message, location)
        # ElementTree attaches parser metadata after constructing the
        # SyntaxError. Its column is zero-based and independent of offset.
        if kind is getattr(sys.modules.get("xml.etree.ElementTree"), "ParseError", None):
            for key in ("code", "position"):
                if key in vars(exc):
                    vars(error)[key] = vars(exc)[key]
        return error
    # On Python 3.10 neither asyncio nor futures timeouts inherit OSError.
    # Use the original class without importing asyncio on the discovery path.
    if kind.__name__ == "TimeoutError" and kind.__module__ in (
        "asyncio.exceptions", "concurrent.futures._base",
    ):
        return kind(*(_display_arg(arg) for arg in exc.args))
    if isinstance(exc, FutureCancelledError):
        # Callers must still recognize cancellation after masking the message.
        return FutureCancelledError(*(_display_arg(arg) for arg in exc.args))
    if isinstance(exc, ZipImportError):
        return ZipImportError(display_path(exc), name=exc.name, path=exc.path)
    if isinstance(exc, ImportError):
        kind = ModuleNotFoundError if isinstance(exc, ModuleNotFoundError) else ImportError
        return kind(display_path(exc), name=exc.name, path=exc.path)
    if isinstance(exc, OSError):
        # Backend-defined exception names cannot appear in the traceback.
        if exc.errno is None:
            return kind(display_path(exc))
        # str(exc) already includes errno and filename. Format each field once.
        args = [exc.errno, display_path(exc.strerror)]
        if exc.filename is not None:
            args.append(display_path(exc.filename))
        if exc.filename2 is not None:
            args.extend((None, display_path(exc.filename2)))
        return kind(*args)
    if isinstance(exc, NameError):
        # A name lookup on the replacement traceback can suggest another
        # symbol. Keep the error category and message, not the lookup key.
        return kind(display_path(exc))
    if isinstance(exc, AttributeError):
        # Do not let traceback formatting look up candidates on the original object.
        error = kind(display_path(exc))
        error.name = exc.name
        error.obj = None
        return error
    if isinstance(
        exc, (ValueError, TypeError, LookupError, RuntimeError, AssertionError,
              MemoryError, EOFError, ArithmeticError)
    ):
        return kind(*(_display_arg(a) for a in exc.args))
    return _compatible_error(exc)


def _visible_cause(exc: BaseException) -> BaseException | None:
    if exc.__cause__ is not None:
        return exc.__cause__
    return None if exc.__suppress_context__ else exc.__context__


def _clean_error(exc: BaseException, parent: _Cleanup) -> BaseException:
    # Detach every visible link. An implicit context would be overwritten
    # when raising inside an except block, so make it an explicit cause.
    state = _Cleanup(parent)
    seen = state.ancestors
    seen.add(id(exc))
    head = tail = _copy_error(exc, state)
    cause = _visible_cause(exc)
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        tail.__cause__ = _copy_error(cause, state)
        tail = tail.__cause__
        cause = _visible_cause(cause)
    return head


def _unsafe_frame(tb: TracebackType) -> bool:
    code = tb.tb_frame.f_code
    if _BACKEND.search(code.co_filename) or _BACKEND.search(code.co_name):
        return True
    start = end = tb.tb_lineno
    if hasattr(code, "co_positions") and tb.tb_lasti >= 0:
        # Match traceback's instruction span (two bytes per code unit on CPython).
        position = next(islice(code.co_positions(), tb.tb_lasti // 2, None), None)
        if position is not None:
            start = position[0] or start
            end = position[1] or start
    # linecache can invoke a custom loader's get_source(). A failed lookup
    # must not replace the patch failure or leak the loader's diagnostic.
    try:
        # Match traceback's cache validation before trusting the source line.
        linecache.checkcache(code.co_filename)
        if not start:
            return False
        # CPython can render REPL lines from the code object even when
        # the filename lookup is empty. Older versions lack this fallback.
        from_code = getattr(linecache, "_getline_from_code", None)
        for number in range(start, (end or start) + 1):
            line = linecache.getline(code.co_filename, number, tb.tb_frame.f_globals)
            if from_code and code.co_filename.startswith("<") and not line.rstrip():
                line = from_code(code, number)
            if _BACKEND.search(line):
                return True
        return False
    except Exception:
        return True


def safe_cause(exc: BaseException, *, _state: _Cleanup | None = None) -> BaseException:
    """Check visible causes, nested groups, notes and frame names before logging."""
    state = _state or _Cleanup()
    try:
        return _scan_error(exc, state)
    except Exception:
        # Third-party exceptions can raise while reading suggestion metadata,
        # formatting their message or iterating notes.
        return _clean_error(exc, state)


def _scan_error(exc: BaseException, state: _Cleanup) -> BaseException:
    pending = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in state.ancestors:
            return _clean_error(exc, state)
        if id(current) in seen:
            continue
        seen.add(id(current))
        fields = vars(current)
        # Defer arbitrary formatters to the guarded copy path. A second
        # call could fail or return different text.
        for key in _DYNAMO_DETAILS:
            value = fields.get(key)
            if value is not None and (
                type(value) not in _STABLE_DETAILS or state.detail(current, key) is not value
            ):
                return _clean_error(exc, state)
        if _is_dynamo_error(current):
            inner = fields.get("inner_exception")
            if isinstance(inner, BaseException):
                pending.append(inner)
            if any(
                isinstance(fields.get(key), str) and _BACKEND.search(fields[key])
                for key in ("msg", "message", "backend_name")
            ):
                return _clean_error(exc, state)
            frames = fields.get("real_stack") or ()
            for frame in (*frames, fields.get("innermost_user_frame_summary")):
                if not isinstance(frame, traceback.FrameSummary):
                    continue
                # traceback also displays captured names and repr strings.
                # Rebuild without locals if either could expose a backend.
                if frame.locals and any(
                    type(text) is not str or _BACKEND.search(text)
                    for item in frame.locals.items() for text in item
                ):
                    return _clean_error(exc, state)
                if any(
                    value is None or _BACKEND.search(value)
                    for value in (frame.filename, frame.name, _frame_line(frame))
                ):
                    return _clean_error(exc, state)
        if _unsafe_type(current):
            return _clean_error(exc, state)
        if isinstance(current, SyntaxError) and any(
            _BACKEND.search(field) for field in (current.filename, current.text) if field
        ):
            return _clean_error(exc, state)
        # Even a neutral lookup can suggest a backend-qualified sibling.
        # Avoid calling arbitrary __dir__ implementations to predict suggestions.
        if isinstance(current, NameError) and current.name is not None:
            return _clean_error(exc, state)
        if isinstance(current, ImportError) and getattr(current, "name_from", None) is not None:
            # Rebuilding preserves name/path without the from-import hint.
            return _clean_error(exc, state)
        if isinstance(current, AttributeError) and current.obj is not None:
            return _clean_error(exc, state)
        frame = current.__traceback__
        while frame is not None:
            if _unsafe_frame(frame):
                return _clean_error(exc, state)
            frame = frame.tb_next
        if _BACKEND.search(str(current)) or any(
            _BACKEND.search(str(note)) for note in getattr(current, "__notes__", ())
        ):
            return _clean_error(exc, state)
        if isinstance(current, getattr(builtins, "BaseExceptionGroup", ())):
            pending.extend(current.exceptions)
        cause = _visible_cause(current)
        if cause is not None:
            pending.append(cause)
    return exc


# Count an event once even if its original exception is raised again. Weak
# values avoid retaining tracebacks and allow the interpreter to reuse ids.
_moved_events = weakref.WeakValueDictionary()
_move_lock = threading.RLock()


def _move_dynamo_count(original: BaseException, cleaned: BaseException) -> None:
    # Dynamo uses msg for both GraphCompileReason and counter removal.
    # Transfer just this event on re-raise. Formatting a cause alone must
    # not mutate statistics or trigger an import during module discovery.
    module = sys.modules.get("torch._dynamo.exc")
    if not isinstance(original, getattr(module, "Unsupported", ())):
        return
    old = vars(original).get("msg")
    new = vars(cleaned).get("msg")
    if not isinstance(old, str) or not isinstance(new, str) or old == new:
        return
    counters = getattr(sys.modules.get("torch._dynamo.utils"), "counters", {})
    with _move_lock:
        if _moved_events.get(id(original)) is original:
            return
        stats = counters.get(vars(original).get("category"))
        if stats is None or stats.get(old, 0) <= 0:
            return
        _moved_events[id(original)] = original
        stats[new] = stats.get(new, 0) + 1
        stats[old] -= 1
        if not stats[old]:
            del stats[old]


def _move_dynamo_counts(original: BaseException, cleaned: BaseException) -> None:
    # Follow only visible links copied by _clean_error. A child can also
    # occur as a cause, or in several groups, but represents one event.
    if "torch._dynamo.exc" not in sys.modules:
        return
    group = getattr(builtins, "BaseExceptionGroup", ())
    pending = [(original, cleaned)]
    seen = set()
    while pending:
        old, new = pending.pop()
        if old is new or id(old) in seen:
            continue
        seen.add(id(old))
        _move_dynamo_count(old, new)
        if isinstance(old, group) and isinstance(new, group):
            pending.extend(zip(old.exceptions, new.exceptions))
        if _is_dynamo_error(old):
            inner = vars(old).get("inner_exception")
            replacement = vars(new).get("inner_exception")
            if isinstance(inner, BaseException) and isinstance(replacement, BaseException):
                pending.append((inner, replacement))
        cause = _visible_cause(old)
        if cause is not None and new.__cause__ is not None:
            pending.append((cause, new.__cause__))


def cause_for_raise(exc: BaseException) -> BaseException:
    """Commit counter changes only when raising or chaining the cleaned failure."""
    error = safe_cause(exc)
    if error is not exc:
        _move_dynamo_counts(exc, error)
    return error


def check_failure(exc: BaseException) -> None:
    error = cause_for_raise(exc)
    if error is not exc:
        raise error from error.__cause__


def check_import_failure(exc: BaseException) -> None:
    # Avoid importing asyncio during discovery. Direct process-control
    # signals must pass through unchanged.
    cancelled = _async_cancelled_type()
    if isinstance(exc, (Exception, cancelled, getattr(builtins, "BaseExceptionGroup", ()))):
        check_failure(exc)


def import_target(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except BaseException as exc:
        check_import_failure(exc)
        raise
