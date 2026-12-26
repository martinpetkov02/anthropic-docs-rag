"""Single-process HTTP admission boundaries for a public-document service."""
from __future__ import annotations

import hmac
import ipaddress
import json
import os
from collections import OrderedDict,deque
from threading import Lock
from time import monotonic

from app.config import settings

_TRUSTED_PROXY_NETS = (
    ipaddress.ip_network('10.0.0.0/8'),
    ipaddress.ip_network('172.16.0.0/12'),
    ipaddress.ip_network('192.168.0.0/16'),
    ipaddress.ip_network('100.64.0.0/10'),
    ipaddress.ip_network('fc00::/7'),
)


def _is_trusted_proxy_peer(host: str) -> bool:
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return addr.is_loopback or any(addr in net for net in _TRUSTED_PROXY_NETS if addr.version == net.version)


class AccessBoundary:
    def __init__(self,app):
        self.app = app
        self.rates = OrderedDict()
        self.lock = Lock()

    async def __call__(self,scope,receive,send):
        if scope['type'] != 'http':
            return await self.app(scope,receive,send)
        config = settings()
        headers = {}
        duplicate_sensitive = False
        for raw_name, raw_value in scope['headers']:
            name = raw_name.lower()
            if name in (b'authorization', b'content-length') and name in headers:
                duplicate_sensitive = True
            headers[name] = raw_value
        path = scope['path']
        def base_security_headers(cache_val: bytes) -> list[tuple[bytes, bytes]]:
            hdrs = [
                (b'x-content-type-options', b'nosniff'),
                (b'cache-control', cache_val),
                (b'referrer-policy', b'no-referrer'),
                (b'permissions-policy', b'geolocation=(), microphone=(), camera=()'),
            ]
            if config.environment == 'service':
                hdrs.append((b'strict-transport-security', b'max-age=63072000; includeSubDomains'))
            return hdrs
        async def error(status,code):
            body = json.dumps({'code':code,'message':'Request rejected.'}).encode()
            hdrs = [
                (b'content-type', b'application/json'),
                *base_security_headers(b'no-store'),
                (b'content-security-policy', b"default-src 'none'; frame-ancestors 'none'"),
            ]
            await send({'type':'http.response.start','status':status,'headers':hdrs})
            await send({'type':'http.response.body','body':body})
        if duplicate_sensitive:
            return await error(400, 'duplicate_header')
        token = os.environ.get('RAG_API_TOKEN','')
        client = (scope.get('client') or ('',))[0]
        is_health = path in ('/health','/api/health')
        is_static_asset = scope['method'] in ('GET','HEAD') and path.startswith('/assets/')
        is_static_ui = scope['method'] in ('GET','HEAD') and (
            path in ('/','/index.html','/favicon.svg') or is_static_asset
        )
        forwarded_proto = headers.get(b'x-forwarded-proto',b'').split(b',',1)[0].strip().lower()
        effective_scheme = (
            'https'
            if scope.get('scheme') == 'https'
            or (config.trust_proxy_headers and _is_trusted_proxy_peer(client) and forwarded_proto == b'https')
            else scope.get('scheme')
        )
        if config.environment == 'service' and effective_scheme != 'https' and client not in ('127.0.0.1','::1'):
            return await error(403,'https_required')
        if not is_health and not is_static_ui and scope['method'] != 'OPTIONS':
            expected = ('Bearer '+token).encode()
            if token and not hmac.compare_digest(headers.get(b'authorization',b''),expected):
                return await error(401,'unauthorized')
            allowed_local = client in ('127.0.0.1','::1','localhost','testclient') or (
                config.environment == 'local' and config.allow_private_peers and _is_trusted_proxy_peer(client)
            )
            if not token and not allowed_local:
                return await error(403,'local_only')
        if path in ('/query','/query/stream','/api/query','/api/query/stream') and scope['method'] == 'POST':
            if headers.get(b'content-encoding',b'identity').strip().lower() != b'identity':
                return await error(415,'unsupported_encoding')
            if headers.get(b'content-type',b'').split(b';',1)[0].strip().lower() != b'application/json':
                return await error(415,'json_required')
            try:
                length = int(headers.get(b'content-length',b'0'))
            except ValueError:
                return await error(400,'invalid_length')
            if length < 0 or length > config.max_body_bytes:
                return await error(413,'body_too_large')
            body = bytearray()
            while True:
                event = await receive()
                if event['type'] == 'http.disconnect':
                    return
                body.extend(event.get('body',b''))
                if len(body) > config.max_body_bytes:
                    return await error(413,'body_too_large')
                if not event.get('more_body'):
                    break
            principal = 'authenticated' if token else (scope.get('client') or ('unknown',))[0]
            now = monotonic()
            with self.lock:
                attempts = self.rates.setdefault(principal,deque())
                while attempts and attempts[0] <= now-60:
                    attempts.popleft()
                allowed = len(attempts) < config.rate_per_minute
                if allowed:
                    attempts.append(now)
                self.rates.move_to_end(principal)
                while len(self.rates) > 1000:
                    self.rates.popitem(last=False)
            if not allowed:
                return await error(429,'rate_limited')
            delivered = False
            original_receive = receive
            async def buffered_receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {'type':'http.request','body':bytes(body),'more_body':False}
                return await original_receive()
            receive = buffered_receive
        async def safe_send(event):
            if event['type'] == 'http.response.start':
                cache_val = b'public, max-age=31536000, immutable' if is_static_asset else b'no-store'
                existing = [
                    (k, v) for k, v in event.get('headers', [])
                    if k.lower() != b'cache-control'
                ]
                event['headers'] = [*existing, *base_security_headers(cache_val)]
                if is_static_ui:
                    event['headers'].append((
                        b'content-security-policy',
                        b"default-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; font-src 'self' data:; object-src 'none'; form-action 'self'; frame-ancestors 'none'; base-uri 'self'",
                    ))
                elif scope['path'] != '/docs':
                    event['headers'].append((b'content-security-policy',b"default-src 'none'; frame-ancestors 'none'"))
            await send(event)
        await self.app(scope,receive,safe_send)
