"""Bounded, content-free process-local operational measurements."""
from collections import deque
from threading import Lock
from math import ceil


_records = deque(maxlen=1000)
_lock = Lock()


def record(control,success: bool, *, elapsed_s: float | None = None) -> None:
    events = list(control.ledger.events)
    neurons = sum(float(e.get('neurons') or 0.0) for e in events if isinstance(e, dict) and e.get('neurons') is not None)
    input_tokens = sum(int((e.get('usage') or {}).get('input_tokens') or 0) for e in events if isinstance(e, dict))
    output_tokens = sum(int((e.get('usage') or {}).get('output_tokens') or 0) for e in events if isinstance(e, dict))
    with _lock:
        _records.append({
            'success':success,
            'elapsed_s':elapsed_s,
            'stages':list(control.stages),
            'public_rate_usd':control.ledger.spent_usd,
            'neurons':neurons,
            'input_tokens':input_tokens,
            'output_tokens':output_tokens,
        })


def _percentiles(values: list[float]) -> dict:
    ordered = sorted(values)
    return {'n':len(ordered),**{f'p{p}_s':round(ordered[ceil(len(ordered)*p/100)-1], 4) for p in (50,95,99)}}


def summary() -> dict:
    with _lock:
        records = list(_records)
    stages = {}
    request_latencies = []
    for row in records:
        if row.get('elapsed_s') is not None:
            request_latencies.append(float(row['elapsed_s']))
        for observation in row['stages']:
            stages.setdefault(observation['stage'],[]).append(observation['elapsed_s'])
    distributions = {name: _percentiles(values) for name, values in stages.items()}
    return {'scope':'last 1000 requests in this process','n':len(records),
            'failed':sum(not row['success'] for row in records),
            'public_rate_usd':sum(row['public_rate_usd'] for row in records),
            'neurons':round(sum(row.get('neurons', 0.0) for row in records), 2),
            'input_tokens':sum(row.get('input_tokens', 0) for row in records),
            'output_tokens':sum(row.get('output_tokens', 0) for row in records),
            'request_latency':_percentiles(request_latencies) if request_latencies else {},
            'stages':distributions,
            'actual_provider_billing_verified':False}
