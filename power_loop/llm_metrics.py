"""Provider-independent response usage/cost extraction, without network calls."""
from __future__ import annotations

import ast
import copy
import functools
import json
import re
from dataclasses import asdict, dataclass, fields
from decimal import Decimal, InvalidOperation, localcontext
from typing import Protocol

from ._vendor.llm_client.interface import LLMTokenUsage
from ._vendor.llm_client.usage_normalization import normalize_usage

_DEFAULT_USAGE_ROOTS = frozenset(
    ('usage', 'x_openai_usage', 'x_usage', 'usage_metadata', 'usageMetadata', 'message')
)
_DEFAULT_COST_ROOTS = frozenset(('usage', 'x_openai_usage', 'x_usage', 'data'))


def _path_root(path) -> str | None:
    if not isinstance(path, str) or not path:
        return None
    root = path.replace('[', '.').replace(']', '').split('.', 1)[0]
    return root or None


class ResponseExtractionError(ValueError):
    """Raised only after a physical response has been retained; never retry it."""


@dataclass(frozen=True)
class ProviderCost:
    amount: str
    currency: str | None = None

    def __post_init__(self):
        amount = exact_amount(self.amount)
        if self.currency is not None and not re.fullmatch(r'[A-Z]{3}', self.currency):
            raise ResponseExtractionError('invalid cost currency')
        object.__setattr__(self, 'amount', amount)


class TokenUsageExtractor(Protocol):
    def extract(self, response: dict) -> LLMTokenUsage | None: ...


class CostExtractor(Protocol):
    def extract(self, response: dict) -> ProviderCost | None: ...


def exact_amount(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal, float)):
        raise ResponseExtractionError('cost is not a decimal number')
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        raise ResponseExtractionError('cost is not a decimal number') from None
    if not amount.is_finite() or amount < 0 or len(str(value)) > 128 or abs(amount.as_tuple().exponent) > 128:
        raise ResponseExtractionError('cost must be finite and nonnegative')
    return format(amount, 'f')


def response_dict(response):
    if isinstance(response, dict):
        return response
    if hasattr(response, 'model_dump'):
        try:
            value = response.model_dump()
            if isinstance(value, dict):
                return value
        except Exception:
            return {}
    if hasattr(response, '__dict__'):
        return {
            key: (response_dict(value) if hasattr(value, 'model_dump') else value)
            for key, value in vars(response).items()
            if not key.startswith('_')
        }
    return {}


def read_path(response, path):
    """A missing/incorrect container is a normal miss, never KeyError/IndexError."""
    if not isinstance(path, str) or not path or len(path) > 512:
        return None
    parts = path.replace('[', '.').replace(']', '').split('.')
    value = response
    for part in parts:
        if isinstance(value, dict):
            value = value.get(part)
        elif isinstance(value, (list, tuple)) and part.isdecimal() and int(part) < len(value):
            value = value[int(part)]
        elif not isinstance(value, (str, bytes, int, float, bool)) and (
            hasattr(value, 'model_dump') or hasattr(value, '__dict__')
        ):
            mapped = response_dict(value)
            value = mapped.get(part) if isinstance(mapped, dict) else None
        else:
            return None
        if value is None:
            return None
    return value


def _token(value):
    number = Decimal(exact_amount(value))
    if number != number.to_integral_value() or number >= 2**63:
        raise ResponseExtractionError('token usage must be a nonnegative integer')
    return int(number)


def _usage(values):
    if values is None:
        return None
    if not isinstance(values, dict):
        raise ResponseExtractionError('usage extractor must return a mapping or None')
    keys = {f.name for f in fields(LLMTokenUsage)} - {'cost'}
    result = {k: _token(v) for k, v in values.items() if k in keys and v is not None}
    if not result:
        return None
    pt = result.get('prompt_tokens')
    ct = result.get('completion_tokens')
    if pt is not None and ct is not None:
        tt = result.get('total_tokens')
        if tt is None or tt < pt + ct:
            result['total_tokens'] = pt + ct
    return LLMTokenUsage(**result)


class DefaultTokenUsageExtractor:
    def extract(self, response):
        for path in ('usage', 'x_openai_usage', 'x_usage', 'usage_metadata', 'usageMetadata', 'message.usage'):
            raw = read_path(response, path)
            if raw is not None and not isinstance(raw, dict):
                raw = response_dict(raw) or None
            if not isinstance(raw, dict):
                continue
            if 'promptTokenCount' in raw or 'candidatesTokenCount' in raw:
                return _usage({'prompt_tokens': raw.get('promptTokenCount'),
                    'completion_tokens': raw.get('candidatesTokenCount'), 'total_tokens': raw.get('totalTokenCount'),
                    'prompt_cached_tokens': raw.get('cachedContentTokenCount')})
            cache_read = raw.get('cache_read_input_tokens')
            cache_creation = raw.get('cache_creation_input_tokens')
            if raw.get('input_tokens') is not None and (cache_read is not None or cache_creation is not None):
                copied = dict(raw)
                input_tokens = _token(raw['input_tokens'])
                read_tokens = _token(cache_read) if cache_read is not None else 0
                creation_tokens = _token(cache_creation) if cache_creation is not None else 0
                copied['prompt_tokens'] = input_tokens + read_tokens + creation_tokens
                copied['prompt_cached_tokens'] = read_tokens if cache_read is not None else None
                copied['prompt_cache_creation_tokens'] = creation_tokens if cache_creation is not None else None
                copied['prompt_cache_miss_tokens'] = input_tokens + creation_tokens
                return _usage(normalize_usage(copied))
            result = _usage(normalize_usage(raw))
            if result is not None:
                return result
        return None


class DefaultCostExtractor:
    def extract(self, response):
        for root in ('usage', 'x_openai_usage', 'x_usage', 'data.usage'):
            amount = read_path(response, root + '.cost')
            if amount is not None:
                return ProviderCost(exact_amount(amount), read_path(response, root + '.currency'))
        return None


@functools.lru_cache(maxsize=128)
def _compile_extractor_cached(code: str):
    tree = ast.parse(code)
    nodes = list(ast.walk(tree))
    if len(nodes) > 1000 or any(isinstance(n, (ast.Import, ast.ImportFrom, ast.While, ast.For,
        ast.AsyncFor, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith, ast.ClassDef)) for n in nodes):
        raise ResponseExtractionError('unsupported extractor code')
    for node in nodes:
        if isinstance(node, ast.Attribute) and node.attr.startswith('_'):
            raise ResponseExtractionError('private attributes are unavailable')
        if isinstance(node, ast.Name) and node.id.startswith('__'):
            raise ResponseExtractionError('private names are unavailable')
    env = {'__builtins__': {'dict': dict, 'list': list, 'str': str, 'int': int, 'len': len,
        'sum': sum, 'min': min, 'max': max, 'isinstance': isinstance}, 'Decimal': Decimal}
    exec(compile(tree, '<response-extractor>', 'exec'), env)
    function = env.get('extract')
    if not callable(function):
        raise ResponseExtractionError('code must declare extract(response)')
    return function


def compile_extractor(code):
    """Trusted host extension; deliberately unavailable in the admin editor.

    The snippet declares extract(response). Imports, loops, private attributes,
    arbitrary builtins and mutation of the original response are unavailable.
    """
    if not isinstance(code, str) or len(code) > 16000:
        raise ResponseExtractionError('invalid extractor code size')
    return _compile_extractor_cached(code)


compile_extractor.cache_info = _compile_extractor_cached.cache_info  # type: ignore[attr-defined]
compile_extractor.cache_clear = _compile_extractor_cached.cache_clear  # type: ignore[attr-defined]


class FieldTokenUsageExtractor:
    def __init__(self, paths):
        allowed = {f.name for f in fields(LLMTokenUsage)} - {'cost'}
        if set(paths) - allowed:
            raise ResponseExtractionError('unknown usage field')
        self.paths = dict(paths)

    def extract(self, response):
        return _usage({k: read_path(response, p) for k, p in self.paths.items()})


class FieldCostExtractor:
    def __init__(self, config):
        self.config = dict(config)

    def extract(self, response):
        value = read_path(response, self.config.get('amount_path'))
        if value is None:
            return None
        currency = read_path(response, self.config.get('currency_path')) or self.config.get('currency')
        return ProviderCost(exact_amount(value), currency)


class ResponseMetrics:
    def __init__(self, config=None, *, usage_extractor=None, cost_extractor=None):
        self.config = copy.deepcopy(config or {})
        if not isinstance(self.config, dict) or set(self.config) - {'usage', 'cost'}:
            raise ResponseExtractionError('invalid extraction configuration')
        for rule in self.config.values():
            if not isinstance(rule, dict) or rule.get('on_error', 'raise') not in ('raise', 'continue'):
                raise ResponseExtractionError('invalid extraction error policy')
        self.usage_extractor = usage_extractor
        self.cost_extractor = cost_extractor
        self._watch_roots = self._compute_watch_roots()

    def _compute_watch_roots(self) -> frozenset[str] | None:
        roots: set[str] = set()
        usage_rule = self.config.get('usage') or {}
        if self.usage_extractor is not None or usage_rule.get('code'):
            return None
        if usage_rule.get('paths'):
            for path in usage_rule['paths'].values():
                root = _path_root(path)
                if root:
                    roots.add(root)
        else:
            roots.update(_DEFAULT_USAGE_ROOTS)

        cost_rule = self.config.get('cost') or {}
        if self.cost_extractor is not None or cost_rule.get('code'):
            return None
        if cost_rule.get('amount_path'):
            for key in ('amount_path', 'currency_path'):
                root = _path_root(cost_rule.get(key))
                if root:
                    roots.add(root)
        else:
            roots.update(_DEFAULT_COST_ROOTS)
        return frozenset(roots)

    def should_inspect(self, response) -> bool:
        if self._watch_roots is None:
            return True
        if isinstance(response, dict):
            return any(response.get(key) is not None for key in self._watch_roots)
        extra = getattr(response, 'model_extra', None)
        if isinstance(extra, dict) and any(extra.get(key) is not None for key in self._watch_roots):
            return True
        return any(getattr(response, key, None) is not None for key in self._watch_roots)

    def extract_usage(self, response):
        rule = self.config.get('usage') or {}
        if rule.get('code'):
            with localcontext() as context:
                context.prec = 80
                extracted = compile_extractor(rule['code'])(copy.deepcopy(response))
            return _usage(extracted) if extracted is not None else None
        extractor = self.usage_extractor or (FieldTokenUsageExtractor(rule['paths']) if rule.get('paths') else DefaultTokenUsageExtractor())
        return extractor.extract(response)

    def extract_cost(self, response):
        rule = self.config.get('cost') or {}
        if rule.get('code'):
            with localcontext() as context:
                context.prec = 80
                value = compile_extractor(rule['code'])(copy.deepcopy(response))
            return ProviderCost(**value) if value is not None else None
        extractor = self.cost_extractor or (FieldCostExtractor(rule) if rule.get('amount_path') else DefaultCostExtractor())
        value = extractor.extract(response)
        if value is not None and value.currency is None and rule.get('currency'):
            value = ProviderCost(value.amount, rule['currency'])
        return value

    def inspect(self, response):
        raw = response_dict(response)
        result = dict(usage=None, cost=None, errors=[], source=raw, config=self.config)
        for name, extract in (('usage', self.extract_usage), ('cost', self.extract_cost)):
            try:
                value = extract(raw)
                result[name] = asdict(value) if value is not None else None
            except Exception as exc:
                rule = self.config.get(name) or {}
                result['errors'].append(dict(interface=name, error=type(exc).__name__,
                    message=str(exc)[:300], on_error=rule.get('on_error', 'raise')))
        # Decimal values are strings in durable evidence, never binary floats.
        return json.loads(json.dumps(result, default=str), parse_constant=str)

    def apply(self, response):
        value = self.inspect(response.raw_completion)
        response.token_usage = LLMTokenUsage(**value['usage']) if value['usage'] is not None else None
        response.provider_cost = ProviderCost(**value['cost']) if value['cost'] is not None else None
        response.debug['response_extraction'] = value
        return response


class ResponseMetricAccumulator:
    """Merge partial stream usage; later actual values replace earlier values."""
    def __init__(self, config=None):
        self.parser = ResponseMetrics(config)
        self.usage = {}
        self.cost = None
        self.errors = []
        self.sources = {}

    def should_inspect(self, response) -> bool:
        return self.parser.should_inspect(response)

    def add(self, response):
        if not self.parser.should_inspect(response):
            return
        try:
            value = self.parser.inspect(response)
        except Exception as exc:
            for name in ('usage', 'cost'):
                self.errors.append(dict(interface=name, error=type(exc).__name__,
                    message='response metrics could not be normalized',
                    on_error=(self.parser.config.get(name) or {}).get('on_error', 'raise')))
            return
        if value['usage'] is not None:
            for k, v in value['usage'].items():
                if v is None or k == 'cost':
                    continue
                prev = self.usage.get(k)
                if isinstance(prev, int) and prev > 0 and isinstance(v, int) and v <= 0:
                    continue
                self.usage[k] = v
            self.sources['usage'] = value['source']
            self.errors = [e for e in self.errors if e.get('interface') != 'usage']
        if value['cost'] is not None:
            try:
                new_amt = Decimal(str(value['cost']['amount']))
                old_amt = Decimal(str(self.cost['amount'])) if self.cost is not None else None
                if old_amt is None or old_amt <= 0 or new_amt > 0:
                    self.cost = value['cost']
                    self.sources['cost'] = value['source']
            except Exception:
                self.cost = value['cost']
                self.sources['cost'] = value['source']
            self.errors = [e for e in self.errors if e.get('interface') != 'cost']
        for error in value['errors']:
            if error not in self.errors:
                self.errors.append(error)
            self.sources[error['interface']] = value['source']

    def snapshot(self):
        try:
            merged = dict(self.usage)
            pt = merged.get('prompt_tokens')
            ct = merged.get('completion_tokens')
            if isinstance(pt, int) and isinstance(ct, int):
                tt = merged.get('total_tokens')
                if tt is None or (isinstance(tt, int) and tt < pt + ct):
                    merged['total_tokens'] = pt + ct
            usage_obj = _usage(merged) if merged else None
            usage = asdict(usage_obj) if usage_obj is not None else None
        except Exception as exc:
            usage = None
            error = dict(interface='usage', error=type(exc).__name__, message='invalid merged token usage',
                on_error=(self.parser.config.get('usage') or {}).get('on_error', 'raise'))
            if error not in self.errors:
                self.errors.append(error)
        return dict(usage=usage,
                    cost=self.cost, errors=self.errors, sources=self.sources, config=copy.deepcopy(self.parser.config))


def enforce_extraction_policy(response):
    value = getattr(response, 'debug', {}).get('response_extraction', {})
    if any(error['on_error'] == 'raise' for error in value.get('errors', [])):
        raise ResponseExtractionError('response_metrics_extraction_failed')
