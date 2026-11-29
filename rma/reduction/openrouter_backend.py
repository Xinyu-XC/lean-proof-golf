"""OpenRouter transport: the only model provider the Arena's closed-source track allows.

`--model openrouter:<slug>` (e.g. openrouter:anthropic/claude-opus-5.5) sends every unit call to OpenRouter's
OpenAI-compatible /chat/completions endpoint. The key comes from OPENROUTER_API_KEY (or a --credentials-file
that holds the key alone) and only ever travels in a request header: never in argv, logs or artifacts.

Budget contract (the track's US$3 per problem at provider list prices, every call counted):
  * before dispatch the ledger HOLDS an upper bound of the call: prompt bytes (never fewer than tokens) at the
    model's most expensive input class (a cache write) plus max_tokens (which bounds reasoning + answer) at the
    output rate;
  * a response that reports its cost SETTLES to that cost (`usage.cost`, the USD OpenRouter billed);
  * a failed or lost request keeps the full hold, so the ledger never under-counts.
So a problem's sum in usage.jsonl is an upper bound of what OpenRouter billed for it, and a per-problem cap of
3.0 cannot be exceeded. `probe()` makes no paid call: it checks the key (GET /key) and the model (GET /models).

Two request formats: OpenRouterMessagesBackend (POST /messages, OpenRouter's Anthropic-compatible endpoint) is what
`rma reduce` builds; it takes the per-call effort, the cache marks and the summarized thinking golf's Claude calls
use. OpenRouterBackend (POST /chat/completions) is the older OpenAI-format transport, kept for its tests.
"""
from __future__ import annotations
import copy
import http.client
import json
import math
import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from rma.models import ModelRequestError, ModelConfigurationError
from .backend import Ledger, atomic_json, step_effort

PREFIX = 'openrouter'
BASE_URL = 'https://openrouter.ai/api/v1'
# Tests point the transport at a local fake server; a compliance run refuses any other base URL.
BASE_ENV = 'RMA_OPENROUTER_BASE_URL'
KEY_ENV = 'OPENROUTER_API_KEY'
# OpenRouter's reasoning efforts; the harness's xhigh/max map to its highest.
EFFORTS = {'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'high', 'max': 'high'}


def base_url() -> str:
    return os.environ.get(BASE_ENV, BASE_URL).rstrip('/')


def slug_of(model: str) -> str:
    if not model.startswith(PREFIX + ':') or not model.split(':', 1)[1].strip():
        raise ModelConfigurationError(f'{model!r} is not an {PREFIX}:<provider/model> name')
    return model.split(':', 1)[1].strip()


def _context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _get(path: str, key: str | None = None, timeout=60) -> dict:
    headers = {'Authorization': 'Bearer ' + key} if key else {}
    request = urllib.request.Request(base_url() + path, headers=headers, method='GET')
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=_context()) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        raise ModelConfigurationError(f'OpenRouter GET {path} failed with HTTP {exc.code}') from exc
    except (urllib.error.URLError, OSError, json.JSONDecodeError, TimeoutError) as exc:
        raise ModelConfigurationError(f'OpenRouter GET {path} failed ({type(exc).__name__})') from exc


def pricing(model: str) -> dict:
    """List prices of `model` from GET /models (no key needed), USD per million tokens:
    {'input', 'output', 'cache_read', 'cache_write', 'plan_input'}; plan_input is the most expensive input class."""
    slug = slug_of(model)
    row = next((m for m in _get('/models').get('data', []) if m.get('id') == slug), None)
    if row is None:
        raise ModelConfigurationError(f'OpenRouter does not list model {slug!r}')
    p = row.get('pricing') or {}
    per_m = {k: float(p.get(src) or 0) * 1e6 for k, src in
             (('input', 'prompt'), ('output', 'completion'), ('cache_read', 'input_cache_read'),
              ('cache_write', 'input_cache_write'))}
    if not (per_m['input'] > 0 and per_m['output'] > 0):
        raise ModelConfigurationError(f'OpenRouter lists no token price for {slug!r}')
    per_m['plan_input'] = max(per_m['input'], per_m['cache_write'])
    per_m['context_length'] = row.get('context_length')
    return per_m


def read_key(credentials_file: Path | None = None) -> str:
    key = os.environ.get(KEY_ENV, '')
    if not key and credentials_file is not None:
        key = Path(credentials_file).read_text().strip()
        if '\n' in key:
            raise ModelConfigurationError('The OpenRouter credentials file must hold the key alone')
    if not key.strip():
        raise ModelConfigurationError(f'openrouter:* needs {KEY_ENV} (or --credentials-file with the key)')
    return key.strip()


def billed_usd(usage) -> float | None:
    """The USD OpenRouter reports it billed for one response, or None when the report is not trustworthy."""
    cost = (usage or {}).get('cost') if isinstance(usage, dict) else None
    if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
        return None
    return float(cost)


class OpenRouterBackend:
    """Callable `(unit, observation, system=None) -> text` for every golf / reduce unit."""

    def __init__(self, *, model: str, ledger: Ledger, artifacts: Path, key: str, effort='high',
                 max_output=16000, timeout=1800, scope=None, cache_system=True, effort_fallback=0):
        self.model, self.slug = model, slug_of(model)
        if effort not in EFFORTS:
            raise ModelConfigurationError(f'Unsupported effort {effort!r}')
        self.ledger, self.artifacts, self._key = ledger, Path(artifacts), key
        self.effort, self.max_output, self.timeout, self.scope = effort, max_output, timeout, scope
        self.cache_system = cache_system
        self.effort_fallback, self._truncated = int(effort_fallback or 0), 0
        self.url = base_url() + '/chat/completions'

    def scoped(self, scope: str):
        clone = copy.copy(self); clone.scope = scope; clone._truncated = 0; return clone

    def probe(self):
        """Free checks only (no completion is bought): the key is valid and the model is listed with a price."""
        key = _get('/key', self._key).get('data', {})
        price = pricing(self.model)
        return {'model': self.model, 'url': self.url, 'reply': 'no paid probe',
                'key': {k: key.get(k) for k in ('label', 'limit', 'limit_remaining', 'usage', 'is_free_tier')},
                'pricing_usd_per_m': price, 'usage': {}, 'reserved_usd': 0.0}

    def body(self, observation: str, system: str | None) -> dict:
        messages = []
        if system:
            part = {'type': 'text', 'text': system}
            if self.cache_system:
                # A golf session re-sends the same system prompt every turn: mark it so later turns read it from
                # the provider's prompt cache (billed as cache reads) instead of paying full input again.
                part['cache_control'] = {'type': 'ephemeral'}
            messages.append({'role': 'system', 'content': [part]})
        messages.append({'role': 'user', 'content': observation})
        return {'model': self.slug, 'messages': messages, 'max_tokens': self.max_output,
                'reasoning': {'effort': EFFORTS[self.effort], 'exclude': True},
                'usage': {'include': True}, 'provider': {'require_parameters': True}}

    def __call__(self, unit: str, observation: str, system: str | None = None) -> str:
        rec = self.ledger.reserve((system or '') + observation, self.max_output, scope=self.scope,
                                  model=self.model, unit=unit)
        folder = self.artifacts / rec['id']; folder.mkdir(parents=True)
        used = self.effort
        body = self.body(observation, system)
        atomic_json(folder/'request.json', dict(body, url=self.url))
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), method='POST', headers={
            'Authorization': 'Bearer ' + self._key, 'Content-Type': 'application/json', 'X-Title': 'rma-reduce'})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout, context=_context()) as resp:
                result = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            # An HTTP error is not billed by OpenRouter, but nothing proves that here: keep the hold.
            self.ledger.finish(rec['id'], status='http_error', http_status=exc.code)
            raise ModelRequestError(f'OpenRouter HTTP {exc.code}; reservation retained') from exc
        except (urllib.error.URLError, OSError, json.JSONDecodeError, TimeoutError) as exc:
            self.ledger.finish(rec['id'], status='transport_error', error=type(exc).__name__)
            raise ModelRequestError(f'OpenRouter request failed ({type(exc).__name__}); reservation retained') from exc
        choice = (result.get('choices') or [{}])[0]
        message = choice.get('message') or {}
        text = (message.get('content') or '').strip() if isinstance(message.get('content'), str) else ''
        raw = result.get('usage') or {}
        usage = {'input_tokens': raw.get('prompt_tokens'), 'output_tokens': raw.get('completion_tokens'),
                 'cached_tokens': (raw.get('prompt_tokens_details') or {}).get('cached_tokens'),
                 'reasoning_tokens': (raw.get('completion_tokens_details') or {}).get('reasoning_tokens'),
                 'cost': raw.get('cost')}
        finish = choice.get('finish_reason') or choice.get('native_finish_reason')
        error = result.get('error') or choice.get('error')
        atomic_json(folder/'response.json', {'id': result.get('id'), 'model': result.get('model'),
                                             'provider': result.get('provider'), 'finish_reason': finish,
                                             'error': error, 'usage': usage, 'text': text})
        completed = finish in ('stop', 'end_turn') and bool(text) and not error
        # The billed cost settles the hold whether or not the answer is usable (a truncated reply was still
        # paid for); a missing or implausible cost keeps the upper bound.
        self.ledger.finish(rec['id'], status=finish or ('error' if error else 'unknown'), usage=usage,
                           response_id=result.get('id'), settle_usd=billed_usd(raw))
        note = step_effort(self, finish == 'length', used)
        if not completed:
            raise ModelRequestError(f'OpenRouter returned no usable answer (finish {finish!r}, '
                                    f'{len(text)} chars{", error" if error else ""}){note}; see response artifact')
        return text


# ---------------------------------------------------------------------------------------------------------- Messages
MESSAGES_PATH = '/messages'
# OpenRouter list prices (USD per million tokens) per token class, pinned 2026-10-24 from GET /models; per field the
# live price wins when it is higher, so a price change can only make the booking safer.
PINNED_PRICES = {'anthropic/claude-opus-5.5': {'input': 4., 'output': 20., 'cache_read': .2, 'cache_write': 5.},
                 'anthropic/claude-sonnet-5.5': {'input': 2., 'output': 10., 'cache_read': .1, 'cache_write': 2.5}}
# Refused before any work is done, so not billed: the same call is sent again after a pause.
RETRY_HTTP = (429, 503, 529)


def list_prices(model: str) -> dict:
    """{'input', 'output', 'cache_read', 'cache_write'} USD per million tokens: the higher of GET /models and the pin."""
    pinned = PINNED_PRICES.get(slug_of(model), {})
    try:
        live = pricing(model)
    except ModelConfigurationError:
        if not pinned:
            raise
        live = {}
    return {k: max(float(live.get(k) or 0), float(pinned.get(k) or 0)) for k in ('input', 'output', 'cache_read', 'cache_write')}


def list_cost(usage: dict, price: dict) -> float:
    """USD of one response's reported tokens, each token class at its list price."""
    return (int(usage.get('input_tokens') or 0) * price['input']
            + int(usage.get('cache_creation_input_tokens') or 0) * price['cache_write']
            + int(usage.get('cache_read_input_tokens') or 0) * price['cache_read']
            + int(usage.get('output_tokens') or 0) * price['output']) / 1e6


class OpenRouterMessagesBackend:
    """Callable `(unit, observation, system=None, effort=None) -> text` (effort: this call's, default --effort) over
    OpenRouter's Anthropic-compatible Messages endpoint, POST {base}/messages with the key as a Bearer token.

    Request: the system prompt as one text block with a cache mark (a golf session re-sends it every turn, so later
    turns read it from the prompt cache), the call's effort as output_config.effort (low ... max), max_tokens (it bounds
    thinking and answer together) and, with keep_thinking, thinking {type: adaptive, display: summarized}: the same
    thinking, with its summary returned and kept in response.json; it is never sent back to the model.

    Budget contract as OpenRouterBackend's: the ledger holds an upper bound before dispatch; a response settles to the
    higher of OpenRouter's own bill (usage.cost) and the list price of the tokens it reports, so the ledger never
    under-counts; a failed or lost request keeps its whole hold; HTTP 429/503/529 is not billed and sent again.

    fit_output (--fit-output N): a call whose hold at --max-output-tokens no longer fits the problem's remaining cap is
    sent with the largest max_tokens whose hold fits, but not below N; below N the ledger refuses it as before."""

    def __init__(self, *, model: str, ledger: Ledger, artifacts: Path, key: str, effort='high', max_output=16000,
                 timeout=1800, scope=None, effort_fallback=0, keep_thinking=False, fit_output=None, price=None,
                 retry_wait=6*3600, retry_poll=60):
        self.model, self.slug = model, slug_of(model)
        if effort not in ('low', 'medium', 'high', 'xhigh', 'max'):
            raise ModelConfigurationError(f'Unsupported effort {effort!r}')
        self.ledger, self.artifacts, self._key = ledger, Path(artifacts), key
        self.effort, self.max_output, self.timeout, self.scope = effort, max_output, timeout, scope
        self.effort_fallback, self._truncated = int(effort_fallback or 0), 0
        self.keep_thinking = bool(keep_thinking)
        self.fit_output = int(fit_output) if fit_output else None
        self.price = dict(price) if price else list_prices(model)
        self.retry_wait, self.retry_poll = retry_wait, retry_poll
        self.url = base_url() + MESSAGES_PATH

    def scoped(self, scope: str):
        clone = copy.copy(self); clone.scope = scope; clone._truncated = 0; return clone

    def probe(self):
        """Free checks only (no completion is bought): the key is valid and the model is listed with a price."""
        key = _get('/key', self._key).get('data', {})
        return {'model': self.model, 'url': self.url, 'reply': 'no paid probe',
                'key': {k: key.get(k) for k in ('label', 'limit', 'limit_remaining', 'usage', 'is_free_tier')},
                'pricing_usd_per_m': self.price, 'usage': {}, 'reserved_usd': 0.0}

    def output_cap(self, system: str | None, observation: str) -> int:
        """The next call's max_tokens: --max-output-tokens, or with fit_output the largest that still fits the room."""
        if not self.fit_output or self.scope is None or self.ledger.scope_limit is None:
            return self.max_output
        rin, rout = self.ledger.rates_for(self.model)
        prompt_bytes = len(((system or '') + observation).encode('utf-8'))      # as Ledger.reserve holds it
        fits = int((self.ledger.room(self.scope) * 1e6 - prompt_bytes * rin) / rout)
        return min(fits, self.max_output) if fits >= self.fit_output else self.max_output

    def body(self, observation: str, system: str | None, max_output=None, effort=None) -> dict:
        body = {'model': self.slug, 'max_tokens': max_output or self.max_output,
                'output_config': {'effort': effort or self.effort},
                'messages': [{'role': 'user', 'content': observation}],
                'provider': {'require_parameters': True}}
        if self.keep_thinking:
            body['thinking'] = {'type': 'adaptive', 'display': 'summarized'}
        if system:
            body['system'] = [{'type': 'text', 'text': system, 'cache_control': {'type': 'ephemeral'}}]
        return body

    def _post(self, body: dict) -> dict:
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), method='POST', headers={
            'Authorization': 'Bearer ' + self._key, 'Content-Type': 'application/json', 'X-Title': 'rma-reduce'})
        with urllib.request.urlopen(request, timeout=self.timeout, context=_context()) as resp:
            return json.loads(resp.read().decode())

    def __call__(self, unit: str, observation: str, system: str | None = None, effort: str | None = None) -> str:
        waited = 0
        while True:
            max_output = self.output_cap(system, observation)
            rec = self.ledger.reserve((system or '') + observation, max_output, scope=self.scope,
                                      model=self.model, unit=unit, **({'effort': effort} if effort else {}))
            folder = self.artifacts / rec['id']; folder.mkdir(parents=True)
            used = effort or self.effort
            body = self.body(observation, system, max_output, used)
            atomic_json(folder/'request.json', dict(body, url=self.url))
            try:
                result = self._post(body)
            except urllib.error.HTTPError as exc:
                if exc.code in RETRY_HTTP and waited < self.retry_wait:
                    self.ledger.finish(rec['id'], status='rate_limited', http_status=exc.code, settle_usd=0.0)
                    time.sleep(self.retry_poll); waited += max(self.retry_poll, 1)
                    continue
                # Not proven unbilled: keep the hold.
                self.ledger.finish(rec['id'], status='http_error', http_status=exc.code)
                raise ModelRequestError(f'OpenRouter HTTP {exc.code}; reservation retained') from exc
            except (urllib.error.URLError, OSError, json.JSONDecodeError, TimeoutError, http.client.HTTPException) as exc:
                self.ledger.finish(rec['id'], status='transport_error', error=type(exc).__name__)
                raise ModelRequestError(f'OpenRouter request failed ({type(exc).__name__}); reservation retained') from exc
            stop, blocks, error = result.get('stop_reason'), result.get('content') or [], result.get('error')
            text = ''.join(b.get('text', '') for b in blocks if b.get('type') == 'text').strip()
            raw = result.get('usage') or {}
            usage = {'input_tokens': raw.get('input_tokens'), 'cache_write_tokens': raw.get('cache_creation_input_tokens'),
                     'cache_read_tokens': raw.get('cache_read_input_tokens'), 'output_tokens': raw.get('output_tokens'),
                     'cost': raw.get('cost')}
            billed = billed_usd(raw)
            reported = any(type(raw.get(k)) is int for k in ('input_tokens', 'cache_creation_input_tokens',
                                                             'cache_read_input_tokens', 'output_tokens'))
            listed = list_cost(raw, self.price) if reported else None
            # The higher of the two, never below either: a missing or implausible report keeps the hold.
            cost = max(x for x in (billed, listed) if x is not None) if (billed is not None or reported) else None
            response = {'id': result.get('id'), 'model': result.get('model'), 'provider': result.get('provider'),
                        'stop_reason': stop, 'error': error, 'usage': usage, 'billed_usd': billed,
                        'list_price_usd': listed, 'text': text}
            if self.keep_thinking:
                response['thinking'] = [(b.get('thinking') or '') if b.get('type') == 'thinking' else '[redacted]'
                                        for b in blocks if b.get('type') in ('thinking', 'redacted_thinking')]
            atomic_json(folder/'response.json', response)
            completed = stop == 'end_turn' and bool(text) and not error
            self.ledger.finish(rec['id'], status=stop or ('error' if error else 'unknown'), usage=usage,
                               response_id=result.get('id'), settle_usd=cost)
            note = step_effort(self, stop == 'max_tokens', used)
            if not completed:
                raise ModelRequestError(f'OpenRouter returned no usable answer (stop {stop!r}, {len(text)} chars'
                                        f'{", error" if error else ""}){note}; see response artifact')
            return text
