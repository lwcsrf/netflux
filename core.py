from abc import abstractmethod, ABC
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
from functools import cached_property
from typing import Any, Callable, Dict, List, Optional, Sequence, Type, Union, get_args, Mapping
import inspect
import logging
import math
import sys
import time
from threading import Event, Lock, Thread
from overrides import override

from .providers import ModelNames, Provider

AllowedArgTypeUnion = Union[Type[str], Type[int], Type[float], Type[bool]]
AllowedArgTypeTuple: tuple[type, ...] = tuple(
    inner for t in get_args(AllowedArgTypeUnion) for inner in get_args(t)
)


logger = logging.getLogger(__name__)


class NodeState(Enum):
    Waiting = "Waiting"
    Running = "Running"
    Success = "Success"
    Error = "Error"
    Canceled = "Canceled"

TerminalNodeStates = (NodeState.Success, NodeState.Error, NodeState.Canceled)

class SessionScope(Enum):
    # Refers to the lifetime of the entire top-level invocation tree.
    TopLevel = "TopLevel"
    # Refers to the lifetime of the direct parent Node (if any).
    Parent = "Parent"
    # Refers to the lifetime of the current Node itself.
    Self = "Self"

@dataclass
class TokenUsage:
    # Input tokens that were part of a cache hit
    input_tokens_cache_read: int = 0
    # Input tokens that are not part of any cache hit and whose intermediate internal forward state will be cached for
    # follow-up requests, with a special billing rate for the cache write tokens.
    input_tokens_cache_write: Optional[int] = None
    # Input tokens that were not part of a cache hit. Some model providers (e.g. Gemini) make this a free cache write
    # always, and others (e.g. Anthropic) do not (instead will have a non-null `input_tokens_cache_write`).
    input_tokens_regular: int = 0
    # The sum of the above 3, which are mutually exclusive.
    input_tokens_total: int = 0

    # only the output tokens that were part of reasoning ("thinking"), applicable only if the output breakdown is
    # known.
    output_tokens_reasoning: Optional[int] = None
    # only the output tokens that were part of non-reasoning assistant text or tool calls (sometimes text generated for
    # a tool call argument is a very significant output deliberately), applicable only if the output breakdown is
    # known.
    output_tokens_text: Optional[int] = None
    # the sum of all output tokens (including tool call, reasoning, non-reasoning tokens), which are mutually exclusive.
    output_tokens_total: int = 0

    # Context window token totals for the last completed request-response cycle.
    # These values are overwritten on each cycle to reflect the latest context window size.
    context_window_in: int = 0
    context_window_out: int = 0

@dataclass(frozen=True)
class TokenBill:
    # Mutually exclusive totals of token types for billing purposes.
    input_tokens_cache_read: int = 0
    input_tokens_cache_write: int = 0
    input_tokens_regular: int = 0
    output_tokens_total: int = 0

class SessionBag:
    """
    Thread-safe namespace/key object registry owned by a single Node scope.

    A SessionBag owns the lifecycle of the objects stored within it. `close()` is idempotent,
    causes rejection of future `get_or_put()` calls, and transitively calls `close()` on each
    closeable stored object, and then drops all remaining references even if some cleanup
    failed or some objects are not closeable (so garbage collection finishes the cleanup).

    The Runtime enforces that a Node cannot enter terminal state until its direct children have,
    so ancestor SessionBags remain valid for descendants until the relevant subtree is terminal.
    """
    def __init__(self) -> None:
        self._lock = Lock()
        self._values: Dict[str, Dict[str, Any]] = {}
        self._closed: bool = False

    def get_or_put(self, namespace: str, key: str, factory: Callable[[], Any]) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError("SessionBag is terminally closed")
            ns = self._values.setdefault(namespace, {})
            if key in ns:
                return ns[key]
            value = factory()
            ns[key] = value
            return value

    def close(self) -> None:
        """Idempotently close the bag and release all owned references."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            values = self._values
            self._values = {}

        # Get all the unique object references in the bag with de-dup in case the same object was
        # under multiple keys/namespaces (uncommon).
        unique_objs: List[Any] = list(
            {id(value): value for ns in values.values() for value in ns.values()}.values()
        )

        # The assumption remains that the SessionBag is the sole parent container of these objects
        # and owns their lifecycle, so should transitively close() all such owned objects.
        for obj in unique_objs:
            close = getattr(obj, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.exception(
                        f"SessionBag: close() failed for owned object {obj!r}. "
                        "However, it will be subject to GC.",
                    )

@dataclass(frozen=True)
class FunctionArg:
    name: str
    argtype: AllowedArgTypeUnion
    desc: str = ""
    optional: bool = False
    enum: set[str] | frozenset[str] | None = None

    def __post_init__(self) -> None:
        """Spec-time validation of declared arg type and (optional) enum constraint."""
        if self.argtype not in AllowedArgTypeTuple:
            raise ValueError(
                f"Arg '{self.name}' has unsupported type {self.argtype!r}; "
                f"only {AllowedArgTypeTuple} are allowed."
            )

        if self.enum is not None:
            if self.argtype is not str:
                raise ValueError(
                    f"Arg '{self.name}': enum constraint is only supported for str args."
                )

            if not isinstance(self.enum, (set, frozenset)) or not self.enum:
                raise ValueError(f"Arg '{self.name}': enum must be a set of string literals.")
            # Accomodate Enum object being given for `enum` arg set instead of actual strings
            choices = [
                choice.value if isinstance(choice, Enum) and isinstance(choice, str) else choice
                for choice in self.enum
            ]
            if any(not isinstance(v, str) for v in choices):
                raise ValueError(f"Arg '{self.name}': enum values must be strings.")

            object.__setattr__(self, "enum", frozenset(choices))
            if len(self._enum_by_casefold) != len(choices):
                raise ValueError(
                    f"Arg '{self.name}': enum choices must be unique after casefolding: {sorted(choices)}"
                )

    @cached_property
    def _enum_by_casefold(self) -> dict[str, str]:
        assert self.enum is not None
        return {choice.casefold(): choice for choice in self.enum}

    def validate_value(self, value: Any) -> None:
        self.resolve_value(value)

    def _resolve_numeric_string(self, text: str) -> int | float:
        try:
            # float() checks Python's numeric string syntax for both target types.
            parsed = float(text)
            if self.argtype is float:
                # float() also returns infinity when finite text such as "1e400" overflows.
                if not math.isinf(parsed) or text.strip().lower().lstrip("+-") in ("inf", "infinity"):
                    return parsed
            if self.argtype is int:
                # Use the original digits so rounding cannot turn a fraction into an integer.
                exact = Decimal(text)
                if exact.is_zero():
                    return 0
                if exact.is_finite() and exact == exact.to_integral_value():
                    # An exponent can expand a short string beyond Python's integer digit limit.
                    digit_limit = sys.get_int_max_str_digits()
                    if not digit_limit or exact.adjusted() < digit_limit:
                        return int(exact)
        except (ValueError, InvalidOperation):
            pass
        raise ValueError(f"Arg '{self.name}' expects {self.argtype.__name__}, got {text!r}")

    def resolve_value(self, value: Any) -> Any:
        """Validate a value provided for the argument, and return after acceptable coercions."""
        # Allow None literal only when optional arg.
        if value is None:
            if self.optional:
                return None
            raise ValueError(f"Arg '{self.name}' is required and cannot be None")

        # A quoted JSON null can stand for None only when it isn't a valid string value.
        if self.optional and isinstance(value, str) and value == "null":
            if self.argtype is not str or (self.enum is not None and "null" not in self._enum_by_casefold):
                return None

        # JSON numbers can be parsed as int where arg expects float, or vice versa. Weed out the legal cases
        if self.argtype is float and type(value) is int:
            try:
                return float(value)
            except OverflowError:
                raise ValueError(f"Arg '{self.name}' expects float, got an integer outside the float range") from None
        # At magnitude 2**53 and above, neighboring integers can round to the same float.
        if self.argtype is int and type(value) is float and value.is_integer() and abs(value) < 2**53:
            return int(value)

        if isinstance(value, str) and self.argtype in (int, float):
            return self._resolve_numeric_string(value)

        if self.argtype is bool:
            if type(value) is bool:
                return value
            if type(value) is int and value in (0, 1):
                return bool(value)
            if isinstance(value, str):
                token = value.strip().lower()
                if token in ("true", "1"):
                    return True
                if token in ("false", "0"):
                    return False
            raise ValueError(f"Arg '{self.name}' expects bool, got {type(value).__name__}")

        if self.argtype is int and type(value) is bool:
            raise ValueError(f"Arg '{self.name}' expects int, got bool")

        if self.argtype is float and type(value) is bool:
            raise ValueError(f"Arg '{self.name}' expects float, got bool")

        if not isinstance(value, self.argtype):
            raise ValueError(
                f"Arg '{self.name}' expects {self.argtype.__name__}, got {type(value).__name__}"
            )

        # Enum constraint (strings only). Give a model useful feedback for retries.
        if self.enum:
            canonical = self._enum_by_casefold.get(value.casefold())
            if canonical is None:
                allowed = ", ".join(sorted(self.enum))
                raise ValueError(
                    f"Arg '{self.name}' must be one of: {allowed}; got '{value}'"
                )
            return canonical
        return value

class Function(ABC):
    def __init__(
        self,
        name: str,
        desc: str,
        args: Sequence[FunctionArg],
    ) -> None:
        self.name = name
        self.desc = desc
        self.args: List[FunctionArg] = list(args)

    def validate_coerce_args(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate whether an invocation with the given `args` is valid for this Function.
        """
        expect: Dict[str, FunctionArg] = {a.name: a for a in self.args}
        unknown = set(args.keys()) - set(expect.keys())
        if unknown:
            raise ValueError(
                f"Unknown arg(s) for {self.name}: {sorted(unknown)}; expected {sorted(expect)}"
            )

        # Only required (non-optional) args must be present.
        missing = [name for name, spec in expect.items() if name not in args and not spec.optional]
        if missing:
            raise ValueError(
                f"Missing required arg(s) for {self.name}: {missing}"
            )

        # Validate provided values (optional args may be omitted; if explicitly given as None,
        # `resolve_value()` will accept only when optional=True).
        # Here we also do light coercion for types where it makes sense.
        coerced: Dict[str, Any] = {}
        for arg_name, arg_val in args.items():
            spec = expect[arg_name]
            coerced[arg_name] = spec.resolve_value(arg_val)
        return coerced

    @property
    @abstractmethod
    def uses(self) -> List['Function']:
        raise NotImplementedError()

    def is_agent(self) -> bool:
        return isinstance(self, AgentFunction)

    def is_code(self) -> bool:
        return isinstance(self, CodeFunction)

class AgentFunction(Function):
    """
    Declarative specification for an LLM-backed Function.

    Provider implementations may invoke child Functions while driving the agent loop. Only the
    main thread that entered the provider's `run()` method may call `RunContext.invoke()` or any
    `RunContext.post_*()` method, otherwise behavior is undefined; helper threads spawned by the
    main thread must not touch those APIs.
    
    If the agent determines its own outcome before those direct children finish and does not wait on children,
    the Runtime keeps the node in Running state until the children are terminal. Thus, once the
    agent node is terminal, its descendant subtree is terminal too, and that terminal outcome is immutable.
    """
    def __init__(
        self,
        *,
        name: str,
        desc: str,
        args: Sequence[FunctionArg],
        system_prompt: str,
        user_prompt_template: str,
        uses: Sequence[Function] = (),
        uses_recursion: bool = False,
        default_model: Provider = Provider.Anthropic,
        allow_models: Optional[Sequence[Provider]] = None,
    ) -> None:
        super().__init__(name, desc, args)
        self.default_model = default_model
        self.system_prompt = system_prompt
        self.user_prompt_template = user_prompt_template
        self.uses_funcs: List[Function] = list(uses)
        self.uses_recursion = uses_recursion

        if uses_recursion and self not in self.uses_funcs:
            self.uses_funcs.append(self)

        # Check if any Functions have dup names.
        names = [t.name for t in self.uses_funcs]
        dups = [n for n in set(names) if names.count(n) > 1]
        if dups:
            raise ValueError(f"{name}: duplicate tool names not allowed: {sorted(dups)}")

        # Validate `allow_models`.
        if any(arg.name == "provider" for arg in self.args):
            raise ValueError(f"{name}: argument 'provider' is reserved for agent invocation control.")
        self.allow_models: tuple[Provider, ...] = tuple(Provider) if allow_models is None else tuple(allow_models)
        if not self.allow_models or any(not isinstance(p, Provider) for p in self.allow_models):
            raise ValueError(f"{name}: allow_models must be a non-empty sequence of Provider values.")
        assert self.default_model in self.allow_models, f"{name}: default_model must be in allow_models."

    @property
    def uses(self) -> List[Function]:
        return list(self.uses_funcs)

class CodeFunction(Function):
    """
    Declarative specification for deterministic Python code executed with a RunContext.

    The callable's main invocation thread is the only thread that may call
    `RunContext.invoke()` or any `RunContext.post_*()` method; helper threads spawned by the
    main thread must not touch those APIs, otherwise the behavior is undefined.
    
    Authors should prefer ordinary control flow: return a value for success and raise
    an Exception for failure. If the callable launches child Functions and does not wait on them
    all, the Runtime keeps the node in Running state until its direct children are terminal. Thus,
    once the code node is terminal, its descendant subtree is terminal too, and that terminal
    outcome is immutable.
    """
    def __init__(
        self,
        *,
        name: str,
        desc: str,
        args: Sequence[FunctionArg],
        callable: Callable[..., Any],
        uses: Sequence[Function] = (),
    ) -> None:
        super().__init__(name, desc, args)
        self.callable = callable
        self._uses: List[Function] = list(uses)
        self._validate_callable_signature()

        # Check if any Functions have duplicate names.
        names = [t.name for t in self._uses]
        dups = [n for n in set(names) if names.count(n) > 1]
        if dups:
            raise ValueError(f"{self.name}: duplicate uses names not allowed: {sorted(dups)}")

    @property
    def uses(self) -> List[Function]:
        return list(self._uses)

    def _validate_callable_signature(self) -> None:
        sig = inspect.signature(self.callable)
        params = list(sig.parameters.values())
        if not params or params[0].kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.POSITIONAL_ONLY):
            raise TypeError(f"{self.name}: first parameter must be a RunContext")

        # Forbid varargs/kwargs to keep the contract tight
        if any(p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params):
            raise TypeError(f"{self.name}: *args/**kwargs are not allowed; declare explicit parameters matching FunctionArg[]: {self.args}")

        # Check contract:
        # - All arguments after RunContext must be KEYWORD_ONLY (use *, before them).
        # - Required args (optional=False): no default.
        # - Optional args (optional=True): default must be None.
        remaining: List[inspect.Parameter] = params[1:]

        non_kwonly = [p.name for p in remaining if p.kind is not inspect.Parameter.KEYWORD_ONLY]
        if non_kwonly:
            raise TypeError(
                f"{self.name}: all callable parameters after RunContext must be keyword-only; "
                f"violations: {non_kwonly}"
            )

        expected = [a.name for a in self.args]
        actual = [p.name for p in remaining if p.kind is inspect.Parameter.KEYWORD_ONLY]
        if actual != expected:
            raise TypeError(f"{self.name}: callable signature args {actual} do not match spec {expected}")

        # Default value rules per optionality
        by_name: Dict[str, inspect.Parameter] = {p.name: p for p in remaining}
        for a in self.args:
            p = by_name[a.name]
            if a.optional:
                # Optional must have default=None
                if p.default is inspect._empty:
                    raise TypeError(
                        f"{self.name}: optional arg '{a.name}' must have default=None"
                    )
                if p.default is not None:
                    raise TypeError(
                        f"{self.name}: optional arg '{a.name}' default must be None, got {p.default!r}"
                    )
            else:
                # Required must not have a default
                if p.default is not inspect._empty:
                    raise TypeError(
                        f"{self.name}: required arg '{a.name}' must not have a default"
                    )

@dataclass(frozen=True)
class TranscriptPart:
    pass

@dataclass(frozen=True)
class UserTextPart(TranscriptPart):
    text: str

@dataclass(frozen=True)
class ModelTextPart(TranscriptPart):
    text: str

@dataclass(frozen=True)
class ModelStatusPart(TranscriptPart):
    """Primitive for specially representing status updates provided by the model via function call."""
    text: str
    tool_use_id: Optional[str] = None

@dataclass(frozen=True)
class ToolUsePart(TranscriptPart):
    tool_use_id: str
    tool_name: str
    args: Mapping[str, Any]

@dataclass(frozen=True)
class ToolResultPart(TranscriptPart):
    tool_use_id: str
    tool_name: str
    outputs: Any
    is_error: bool

@dataclass(frozen=True)
class ThinkingBlockPart(TranscriptPart):
    content: str
    signature: str
    redacted: bool = False

@dataclass(frozen=True)
class TranscriptPosition:
    """Before part_index, or at a Python string offset within that text part.
    Part indexes stay fixed; extending trailing text must preserve its prefix.
    `part_index == len(transcript)`, with no offset, denotes the current end.
    Used to locate `IntermediateEvent`s relative to `TranscriptPart`s.
    """
    part_index: int
    text_offset: Optional[int] = None

@dataclass(frozen=True)
class IntermediateEvent:
    """
    An observation anchored to published transcript content, in an AgentNode.
    """
    position: TranscriptPosition

@dataclass(frozen=True)
class Continuation(IntermediateEvent):
    """Sentinel to indicate when a successful provider hop
    is continuing into another request as part of a multi-hop."""

@dataclass(frozen=True)
class RetriableException(IntermediateEvent):
    """
    A retriable Exception (intermediate; not any Node's outcome) during
    one iteration of an AgentNode's outer thinking-tools loop. Attempt is
    zero-based and resets after the agent loop has a successful request.
    """
    exception: Exception
    attempt: int
    backoff_seconds: Optional[float] = None
    backoff_started_at: Optional[float] = None

@dataclass
class RunContext:
    runtime: 'Runtime'      # type: ignore
    node: Optional['Node']  # None outside of any top-level task.
    object_bags: Dict[SessionScope, SessionBag] = field(default_factory=dict)
    cancel_event: Optional[Event] = None

    def invoke(
        self,
        fn: Function,
        args: Dict[str, Any],
        provider: Optional[Provider] = None,
        cancel_event: Optional[Event] = None,
        tool_use_id: Optional[str] = None,
        max_agent_levels: Optional[int] = None,
    ) -> 'Node':
        """
        Proxy to the Runtime to invoke a Function and create associated Node + edges.
        Returns the created `Node`.

        For AgentFunction calls only, a non-None `provider` overrides provider selection.
        Otherwise, inherit the nearest ancestor AgentNode's provider, skipping CodeNodes,
        if it is in the invoked function's `allow_models`; use its `default_model` when
        there is no agent ancestor or the inherited candidate is excluded.

        Provide `cancel_event` to enforce a particular cancellation scope for the child node.
        When omitted, the Runtime inherits the caller's CancelEvent (if any). It is correct
        practice to make sure a custom `cancel_event` has cancelation criteria that includes
        that of the caller (downward cancelation propagation).

        Provide `tool_use_id` to associate this invocation with a specific model tool call.
        This is used to correlate AgentNode's transcript ToolUsePart/ToolResultPart
        entries with child Nodes. When None, no tool_use_id is set on the child Node.

        Top-level invocations may provide `max_agent_levels`; otherwise the Runtime's
        default is used. Descendant invocations inherit it and must not provide it.
        """
        return self.runtime.invoke(
            self.node,
            fn,
            args,
            provider=provider,
            cancel_event=cancel_event,
            tool_use_id=tool_use_id,
            max_agent_levels=max_agent_levels,
        )

    def post_running(self) -> None:
        if self.node is None:
            raise RuntimeError("post_running may only be called from within a Node execution context")
        self.runtime.post_running(self.node)

    def post_success(self, outputs: Any) -> None:
        """
        Mark the current node as successful with the given outputs.

        If the node still has direct children running, the Runtime will block here and keep the
        node in Running state until those children have terminated.
        """
        if self.node is None:
            raise RuntimeError("post_success may only be called from within a Node execution context")
        self.runtime.post_success(self.node, outputs)

    def post_exception(self, exception: Exception) -> None:
        """
        Mark the current node as failed with the given exception.

        If the node still has direct children running, the Runtime will block here and keep the
        node in Running state until those children have terminated.
        """
        if self.node is None:
            raise RuntimeError("post_exception may only be called from within a Node execution context")
        self.runtime.post_exception(self.node, exception)

    def post_cancel(self, exception: Optional['CancellationException'] = None) -> None:
        """
        Inform the Runtime that the current Node is being cooperatively canceled.
        The `exception` may be provided to indicate the reason for cancellation,
        otherwise a generic `CancellationException` will be used.

        If the node still has direct children running, the Runtime will block here and keep the
        node in Running state until those children have terminated.
        """
        if self.node is None:
            raise RuntimeError("post_cancel may only be called from within a Node execution context")
        self.runtime.post_cancel(self.node, exception)

    def post_update(self) -> None:
        """Publish observable node state without changing its execution state."""
        if self.node is None:
            raise RuntimeError("post_update may only be called from within a Node execution context")
        self.runtime.post_update(self.node)

    def post_transcript_update(self) -> None:
        if self.node is None:
            raise RuntimeError("post_transcript_update may only be called from within a Node execution context")
        self.runtime.post_transcript_update(self.node)

    def cancel_requested(self) -> bool:
        return bool(self.cancel_event and self.cancel_event.is_set())

    def _resolve_bag(self, scope: SessionScope) -> SessionBag:
        if self.node is None:
            raise RuntimeError("SessionBags are only available within a Node execution context")
        if not self.object_bags:
            raise RuntimeError("SessionBags have not been initialized for this RunContext")
        if scope is SessionScope.Parent and self.node.parent is None:
            raise NoParentSessionError("Current node has no parent.")

        try:
            return self.object_bags[scope]
        except KeyError as exc:
            raise RuntimeError(f"Session scope {scope.value} is not available") from exc

    def get_or_put(
        self,
        scope: SessionScope,
        namespace: str,
        key: str,
        factory: Callable[[], Any],
    ) -> Any:
        """Concurrency-safe get-or-else-create for an object in a session-scoped bag."""
        bag = self._resolve_bag(scope)
        return bag.get_or_put(namespace, key, factory)

@dataclass(frozen=True)
class NodeView:
    id: int
    fn: Function
    inputs: Dict[str, Any]
    state: NodeState
    outputs: Optional[Any]
    exception: Optional[Exception]
    children: tuple['NodeView', ...]
    usage: Optional[TokenUsage]
    transcript: tuple[TranscriptPart, ...]
    started_at: Optional[float]
    ended_at: Optional[float]  # Any terminal state.
    update_seqnum: int  # Seqnum when this NodeView was generated.
    tool_use_id: Optional[str] = None  # The tool_use_id that triggered this Node, if any.
    provider: Optional[Provider] = None

    # Maps id(TranscriptPart) -> child NodeView for ToolUsePart and ToolResultPart entries
    # whose corresponding child exists in `children`. Keyed by Python object id of the exact
    # TranscriptPart instances in `transcript`; values are the exact NodeView instances in
    # `children`. Correlation is done via matching tool_use_id. Entries are absent when no
    # child was created (e.g. invoke_tool_function threw) or not yet created (transient gap).
    transcript_child_map: Mapping[int, 'NodeView'] = field(default_factory=dict)
    intermediate_events: tuple[IntermediateEvent, ...] = ()

    def total_tree_token_bill(self) -> Dict[Provider, TokenBill]:
        bills: Dict[Provider, TokenBill] = {}
        if self.usage is not None:
            if self.provider is None:
                raise ValueError(f"NodeView {self.id} has token usage but no provider")
            bills[self.provider] = TokenBill(
                input_tokens_cache_read=self.usage.input_tokens_cache_read,
                input_tokens_cache_write=self.usage.input_tokens_cache_write or 0,
                input_tokens_regular=self.usage.input_tokens_regular,
                output_tokens_total=self.usage.output_tokens_total,
            )
        for child in self.children:
            for provider, child_bill in child.total_tree_token_bill().items():
                current = bills.get(provider)
                if current is None:
                    bills[provider] = child_bill
                else:
                    bills[provider] = TokenBill(
                        input_tokens_cache_read=current.input_tokens_cache_read + child_bill.input_tokens_cache_read,
                        input_tokens_cache_write=current.input_tokens_cache_write + child_bill.input_tokens_cache_write,
                        input_tokens_regular=current.input_tokens_regular + child_bill.input_tokens_regular,
                        output_tokens_total=current.output_tokens_total + child_bill.output_tokens_total,
                    )
        return bills

class Node(ABC):
    def __init__(
        self,
        ctx: RunContext,
        id: int,
        fn: Function,
        inputs: Dict[str, Any],
        parent: Optional['Node'],
        cancel_event: Optional[Event],
        tool_use_id: Optional[str] = None,  # When created by an AgentNode's function invocation.
    ) -> None:
        self.ctx: RunContext = ctx
        self.id: int = id
        self.fn: Function = fn
        self.outputs: Optional[Any] = None
        self.exception: Optional[Exception] = None
        self.state: NodeState = NodeState.Waiting
        self.parent: Optional[Node] = parent
        self.children: List[Node] = []
        self.thread: Optional[Thread] = None
        self.done: Event = Event()
        self.session_bag: SessionBag = SessionBag()
        self.cancel_event: Optional[Event] = cancel_event
        self.started_at: Optional[float] = None
        self.ended_at: Optional[float] = None
        self.tool_use_id: Optional[str] = tool_use_id

        assert isinstance(ctx, RunContext)
        assert isinstance(fn, Function)

        self.inputs: Dict[str, Any] = fn.validate_coerce_args(dict(inputs))

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} id={self.id} fn={self.fn.name} state={self.state.value}>"

    def start(self) -> None:
        if self.thread is not None:
            return
        self.thread = Thread(target=self.run_wrapper, name=f"netflux-node-{self.id}", daemon=True)
        self.thread.start()

    def run_wrapper(self) -> None:
        self.ctx.post_running()

        try:
            self.run()
        except CancellationException as ex:
            self.ctx.post_cancel(ex)
        except Exception as ex:
            self.ctx.post_exception(ex)
        assert self.state in TerminalNodeStates
        assert self.done.is_set()
        self.on_terminal_cleanup()

    @abstractmethod
    def run(self) -> None:
        raise NotImplementedError

    @property
    def is_done(self) -> bool:
        return self.done.is_set()

    @property
    def agent_lineage_level(self) -> int:
        """Count AgentNodes in this node's immutable, inclusive lineage."""
        level = 0
        current: Optional[Node] = self
        while current is not None:
            if isinstance(current, AgentNode):
                level += 1
            current = current.parent
        return level

    @property
    def heritable_model(self) -> Optional[Provider]:
        """Model available to pass down to child agents.

        For an AgentNode, return its own resolved provider. Otherwise, return the nearest
        agent ancestor's provider, or None if there is no agent in the lineage.
        Each callee applies its allow_models constraint to decide whether to inherit this candidate.
        """
        current: Optional[Node] = self
        while current is not None:
            if isinstance(current, AgentNode):
                return current.provider
            current = current.parent
        return None

    def resolve_unspecified_provider(self, fn: AgentFunction) -> Provider:
        """Choose a child agent's provider when the caller has not supplied one explicitly."""
        candidate = self.heritable_model
        if candidate is not None and candidate in fn.allow_models:
            return candidate
        return fn.default_model

    @property
    def root_ancestor(self) -> 'Node':
        """Return this node's root ancestor through immutable parent links."""
        current: Node = self
        while current.parent is not None:
            current = current.parent
        return current

    def wait(self):
        return self.done.wait()

    def result(self):
        self.wait()
        if self.state == NodeState.Error:
            assert self.exception
            raise self.exception
        if self.state == NodeState.Canceled:
            assert self.exception and isinstance(self.exception, CancellationException)
            raise self.exception
        return self.outputs

    def watch(self, as_of_seq: int = 0, *, timeout: Optional[float] = None) -> Optional[NodeView]:
        """Return the latest NodeView update (blocking until seq > view.update_seqnum).

        If ``timeout`` (seconds) elapses before a newer snapshot is available,
        returns ``None`` (mirroring the underlying condition wait semantics).
        """
        return self.ctx.runtime.watch(self, as_of_seq=as_of_seq, timeout=timeout)

    def is_cancel_requested(self) -> bool:
        if self.cancel_event is None:
            return False
        return self.cancel_event.is_set()

    def on_terminal_cleanup(self) -> None:
        self.session_bag.close()

class CodeNode(Node):
    """
    The invoked CodeFunction is expected to expose a Python callable under the attribute
    `callable` that accepts `(run_ctx, *, arg0, arg1, etc)` and returns any
    string-serializable object.

    A per-invocation RunContext is expected to be created by the Runtime of the
    framework so the Callable can use it to invoke other Functions through the
    framework (thus creating child Nodes). The Callable may return an unstructured or
    structured output, but it must be string-serializable.

    A caller will typically call `node.result()` to wait for completion and get the
    output string. Alternatively, the Callable may raise an Exception, which will be
    propagated upon calling `node.result()`.

    If the Callable explicitly posts a terminal outcome itself via `self.ctx.post_*()`,
    and then later returns or raises, the later return/exception is ignored. Thus, authors
    are encouraged to use return value or exception for signaling the outcome.

    If the Callable launches children and then returns or raises before those children
    are terminal, the Runtime will keep this node in Running state and block its
    terminalization until its direct children are terminal. Authors should still
    explicitly wait on the children they launch where practical, because that is
    cleaner and keeps child results/errors part of normal control flow.
    
    Only the main thread executing the Callable may use `RunContext.invoke()` and
    `RunContext.post_*()`. Helper threads must not touch those APIs, and should be joined before
    the Callable returns, raises, or posts a terminal outcome.
    """
    def __init__(
        self,
        ctx: RunContext,
        id: int,
        fn: Function,
        inputs: Dict[str, Any],
        parent: Optional[Node],
        cancel_event: Optional[Event],
        tool_use_id: Optional[str] = None,
    ):
        super().__init__(ctx, id, fn, inputs, parent, cancel_event, tool_use_id)
        assert isinstance(self.fn, CodeFunction)

    def run(self) -> None:
        assert isinstance(self.fn, CodeFunction)
        try:
            result = self.fn.callable(self.ctx, **self.inputs)
            self.ctx.post_success(result)
        except CancellationException as e:
            self.ctx.post_cancel(e)
        except Exception as e:
            self.ctx.post_exception(e)

class AgentNode(Node):
    """
    Base class for LLM-backed agent invocations. Handles:
      - Templating the initial user prompt from the agent's template + inputs
      - Holding a normalized transcript (user text, thinking, tools, status, and model text)
      - Serializing tool invocations even if the model requests them in parallel

    Subclasses must implement `run()` to drive a provider-specific tool loop, and therein
    use the `RunContext` to submit children `Function` calls as a result of tool use.

    Build tool schemas from `func_args(fn)` and dispatch calls through `invoke_tool_function()`.
    Preserve the original tool arguments, including invocation options, in both transcripts.
    Before returning from `run()`, they should use `self.ctx.post_success()`, `self.ctx.post_exception()`,
    or `self.ctx.post_cancel()`.

    Only the main thread that entered `run()` may call `RunContext.invoke()` or any
    `RunContext.post_*()` method. Helper threads must not touch those APIs, and should be joined
    before `run()` returns, raises, or posts a terminal outcome.

    The Runtime will block terminalization if, and as long as, direct children are still running,
    but provider implementations should still explicitly wait on the children they launch because
    it is cleaner and keeps transcript/error handling deliberate.
    """
    def __init__(
        self,
        ctx: RunContext,
        id: int,
        fn: Function,
        inputs: Dict[str, Any],
        parent: Optional[Node],
        cancel_event: Optional[Event],
        client_factory: Callable[[], Any],
        tool_use_id: Optional[str] = None,
    ) -> None:
        super().__init__(ctx, id, fn, inputs, parent, cancel_event, tool_use_id)
        assert isinstance(fn, AgentFunction), "AgentNode must wrap an AgentFunction"
        self.agent_fn: AgentFunction = fn
        self.transcript: List[TranscriptPart] = []
        # Append-only; collection order breaks ties at the same transcript position.
        self.intermediate_events: List[IntermediateEvent] = []

        if not callable(client_factory):
            raise TypeError("AgentNode requires a callable client_factory")
        self.client_factory: Callable[[], Any] = client_factory

        # For each `Function` the agent may invoke, map from string tool names
        # (as will be referred to by model tool call responses) to the `Function`.
        self.func_map: Dict[str, Function] = {t.name: t for t in self.agent_fn.uses}

    def get_transcript(self) -> List[TranscriptPart]:
        return list(self.transcript)  # shallow copy

    @property
    def transcript_end_position(self) -> TranscriptPosition:
        """Latest transcript end position"""
        if self.transcript and isinstance(self.transcript[-1], ModelTextPart):
            return TranscriptPosition(len(self.transcript) - 1, len(self.transcript[-1].text))
        return TranscriptPosition(len(self.transcript))

    def _record_intermediate_event(self, event: IntermediateEvent) -> None:
        # Like transcript updates, recording belongs to the node's execution thread.
        self.intermediate_events.append(event)
        self.ctx.post_update()

    def record_retriable_exception(
        self,
        exception: Exception,
        *,
        attempt: int,
        backoff_seconds: Optional[float] = None,
    ) -> None:
        """
        Record a retriable, intermediate Exception in the agent loop.
        Any backoff interval sleep is commenced by the agent loop after calling this.
        """
        if backoff_seconds is not None and backoff_seconds <= 0:
            backoff_seconds = None
        self._record_intermediate_event(RetriableException(
            position=self.transcript_end_position,
            exception=exception,
            attempt=attempt,
            backoff_seconds=backoff_seconds,
            backoff_started_at=time.time() if backoff_seconds is not None else None,
        ))
        retry = (
            f"scheduled backoff {backoff_seconds:g}s"
            if backoff_seconds is not None else "immediate retry, no backoff"
        )
        logger.error(
            "Node %s (%s) retriable exception (attempt %s, %s): %s",
            self.id, self.fn.name, attempt, retry, _format_exception_for_log(exception),
        )

    def record_continuation(self) -> None:
        """Record a Continuation in the agent loop."""
        self._record_intermediate_event(Continuation(self.transcript_end_position))

    @property
    @abstractmethod
    def token_usage(self) -> TokenUsage:
        raise NotImplementedError

    @property
    @abstractmethod
    def provider(self) -> Provider:
        """Return this node's resolved provider."""
        raise NotImplementedError

    @override
    def run_wrapper(self) -> None:
        self.ctx.post_running()
        try:
            self.run()
        except AgentException as e:
            # Safety: agents shouldn't bubble this far, but if they do, honor it.
            self.ctx.post_exception(e)
        except CancellationException as e:
            # Safety: agents shouldn't bubble this far, as they would have `post_cancel()`
            # already in their `run()`, but if they do, honor it.
            self.ctx.post_cancel(e)
        except Exception as ex:
            # Any other case must be a provider fault.
            mpe = ModelProviderException(
                message=f"The provider of the agent's model (the driver) faulted due to: "
                        f"{self.stringify_exception(ex)}",
                provider=type(self),
                agent_name=self.agent_fn.name,
                node_id=self.id,
                inner_exception=ex,
            )
            self.ctx.post_exception(mpe)
        assert self.state in TerminalNodeStates
        assert self.done.is_set()
        self.on_terminal_cleanup()

    def build_user_text(self) -> str:
        # Templated user prompt injection.
        # Default omitted optional arguments locally; keep the invocation inputs unchanged.
        prompt_inputs = dict(self.inputs)  # copy
        for arg in self.agent_fn.args:
            if arg.optional:
                prompt_inputs.setdefault(arg.name, None)
        # This will raise on any invalid substitutions (todo: dedicated exception).
        return self.agent_fn.user_prompt_template.format(**prompt_inputs)

    def system_prompt(self) -> str:
        """
        Compose this invocation's system text.
        Any invocation-specific injection is done here, e.g. lineage-level warnings.
        """
        level = self.agent_lineage_level
        max_levels = self.ctx.runtime.max_agent_levels(self.root_ancestor)
        if level != max_levels:
            return self.agent_fn.system_prompt

        warning = (
            f"WARNING: You are at Agent level {level} of {max_levels} in this call tree, "
            "the deepest permitted level. Any direct or indirect attempt to create another sub-agent on this "
            "lineage will fail. Non-agentic functions remain available, but any agent they "
            "invoke will also be rejected."
        )
        if not self.agent_fn.system_prompt:
            return warning
        return f"{self.agent_fn.system_prompt}\n\n{warning}"

    @staticmethod
    def _tool_providers(fn: AgentFunction) -> dict[str, Provider]:
        return {p.value.lower(): p for p in fn.allow_models}

    def provider_arg_spec(self, fn: AgentFunction) -> FunctionArg:
        """Provider control argument for this callee, including its actual omitted-value behavior."""
        providers = self._tool_providers(fn)
        names = {p: name for name, p in providers.items()}
        provider_choices = ", ".join(f"`{names[p]}` ({ModelNames[p]})" for p in fn.allow_models)
        model = self.resolve_unspecified_provider(fn)
        behavior = "inherit" if model == self.heritable_model else "use default"
        # Inherit only an allowed model; otherwise use fn.default_model,
        # which the AgentFunction ctor already asserted is in fn.allow_models.
        assert model in fn.allow_models
        return FunctionArg(
            name="provider",
            argtype=str,
            desc=(f"Model provider to use for the agentic function call. Options: {provider_choices}. "
                  f"Omit or null: will {behavior} `{names[model]}`."),
            optional=True,
            enum=set(providers),
        )

    def func_args(self, fn: Function) -> List[FunctionArg]:
        """All model-facing arguments to invoke a Function, including both func signature and
        framework-injected control args, e.g. model selection for an AgentFunction call.

        When adding a control argument, update both this method to inject its specification
        and invoke_tool_function() to validate, extract, and route its value.
        """
        args = list(fn.args)
        if isinstance(fn, AgentFunction):
            args.append(self.provider_arg_spec(fn))
        return args

    def invoke_tool_function(
        self, tool_name: str, tool_args: Dict[str, Any], tool_use_id: str,
    ) -> Node:
        if tool_name not in self.func_map:
            raise RuntimeError(
                f"Invoking unknown tool: '{tool_name}'. Tools available: {self.func_map.keys()}")
        fn: Function = self.func_map[tool_name]

        # Re-route injected control arguments for AgentFunction calls.
        # E.g. non-signature `provider` arg is extracted and used to configure the invoke.
        args: Dict[str, Any] = dict(tool_args)
        provider: Provider | None = None
        if isinstance(fn, AgentFunction):
            prov = self.provider_arg_spec(fn).resolve_value(args.pop("provider", None))
            provider = self._tool_providers(fn)[prov] if prov is not None else None
        return self.ctx.invoke(fn, args, provider=provider, tool_use_id=tool_use_id)

    @staticmethod
    def escape_tool_result_surrogates(text: str) -> str:
        """Escape lone surrogates (e.g. from POSIX paths) before a provider encodes the result."""
        return text.encode("utf-8", errors="backslashreplace").decode("utf-8")

    @staticmethod
    def stringify_exception(ex: Exception) -> str:
        """Convert an exception to a single-line string with its type and message.
        Subtypes can use this to ensure adherence to the prescribed contract:
            "{type}: {string_rep}"
        E.g.:
            "FileNotFoundError: [Errno 2] No such file or directory: 'config.json'"
        """
        return f"{type(ex).__name__}: {ex.__str__()}"

class NoParentSessionError(Exception):
    pass

class AgentException(Exception):
    """Exception raised when an agent decides to invoke `RaiseException` by its own volition.

    This exception differentiates agent-initiated errors from infrastructure/service errors.
    Used when an agent explicitly decides to fault for any reason related to its task execution.
    Examples:
    - Tool use (`CodeFunction`) errors (e.g. file not found, invalid argument, etc).
    - Recurrent sub-agent (`AgentFunction`) errors make this agent unable to complete its task.
    - Missing context or preconditions that the agent deems necessary to complete its task.
    - Agent explicitly decides to abort its task for any reason.

    Attributes:
        message: The error detail produced by the agent
        agent_name: Name of the faulting agent
        node_id: Instance ID of the Node that faulted
    """

    def __init__(self, message: str, agent_name: str, node_id: int):
        super().__init__(message)
        self.message = message
        self.agent_name = agent_name
        self.node_id = node_id

    def __str__(self) -> str:
        return f"Agent '{self.agent_name}' (node {self.node_id}): {self.message}"

class ModelProviderException(Exception):
    """Exception raised when AgentNode implementations (`see: providers/`) fail for any reason.

    This exception is always unrelated to the agent's task and is never raised by the agent.
    Used for infrastructure, configuration, or service-level failures.

    Examples include:
    - Provider AgentNode malimplementation (not following protocol; not using SDK correctly)
    - Connection socket broken or can't open to remote service; timeouts or network failures.
    - Authentication / configuration issues
    - Provider overloaded, client rate-limited, load shedding or quota issues
    - Core framework bugs during ctx.invoke(..)
    - Other faults by the remote provider service

    Attributes:
        message: The error message
        provider: Name of the provider class that faulted
        agent_name: Name of agent being processed when provider faulted
        node_id: Instance ID of the Agent being processed
        inner_exception: The original exception (e.g. from SDK) that caused this failure
    """

    def __init__(self, message: str, provider: type, agent_name: str,
                 node_id: int, inner_exception: Optional[Exception] = None):
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.agent_name = agent_name
        self.node_id = node_id
        self.inner_exception = inner_exception

    def __str__(self) -> str:
        base_msg = f"'{self.provider.__name__}' failed processing agent '{self.agent_name}' (node {self.node_id}): {self.message}"
        if self.inner_exception:
            base_msg += f" (caused by: {AgentNode.stringify_exception(self.inner_exception)})"
        return base_msg

class MaxAgentLevelExceededException(Exception):
    """Raised when an AgentFunction would exceed its tree's lineage limit."""

    def __init__(self, fn_name: str, max_agent_levels: int, attempted_level: int):
        self.fn_name = fn_name
        self.max_agent_levels = max_agent_levels
        self.attempted_level = attempted_level
        super().__init__(
            f"Cannot invoke {fn_name}. Caller is already on the deepest allowed agent "
            f"level in the tree (level {max_agent_levels}). Do not attempt to invoke "
            "more agentic functions, or code functions that invoke agent functions, in your session."
        )

class CancellationException(Exception):
    """Raised when a node cooperatively acknowledges a cancellation request."""

    def __init__(self, message: str = "Operation was canceled (no reason provided)"):
        super().__init__(message)


def _format_exception_for_log(exception: Exception) -> str:
    """Include the exception type and tolerate an unavailable message."""
    try:
        message = str(exception)
    except Exception:
        message = "(message unavailable)"
    return f"{type(exception).__name__}: {message}"
