"""Small key-value cache and daily counters, backed by Redis when configured, otherwise by process memory."""

import json
import logging
import threading
import time
from datetime import UTC, datetime

import redis

from config import Config

logger = logging.getLogger(__name__)

_redis_client = None
_memory = {}  # key -> (expires_at, value)
_lock = threading.Lock()
_MAX_MEMORY_KEYS = 500


def _client():
    global _redis_client
    if _redis_client is None and Config.REDIS_HOST:
        try:
            client = redis.Redis(host=Config.REDIS_HOST, port=Config.REDIS_PORT, socket_timeout=2)
            client.ping()
            _redis_client = client
        except redis.RedisError as e:
            logger.warning("Redis unavailable, using in-memory cache: %s", e)
            Config.REDIS_HOST = ""  # don't retry on every call
    return _redis_client


def _memory_get(key):
    with _lock:
        item = _memory.get(key)
        if item and item[0] > time.time():
            return item[1]
        _memory.pop(key, None)
        return None


def _memory_set(key, value, ttl):
    with _lock:
        if len(_memory) >= _MAX_MEMORY_KEYS:
            now = time.time()
            for k in [k for k, (exp, _) in _memory.items() if exp <= now] or list(_memory)[: _MAX_MEMORY_KEYS // 5]:
                _memory.pop(k, None)
        _memory[key] = (time.time() + ttl, value)


def get_json(key):
    client = _client()
    if client:
        try:
            raw = client.get(key)
            return json.loads(raw) if raw else None
        except (redis.RedisError, ValueError) as e:
            logger.warning("Cache read failed: %s", e)
            return None
    return _memory_get(key)


def set_json(key, value, ttl=None):
    ttl = ttl or Config.CACHE_TTL_SECONDS
    client = _client()
    if client:
        try:
            client.setex(key, ttl, json.dumps(value))
        except redis.RedisError as e:
            logger.warning("Cache write failed: %s", e)
        return
    _memory_set(key, value, ttl)


def increment_daily(name, amount=1):
    """Increment a counter that resets every UTC day; returns the new total."""
    key = f"counter:{name}:{datetime.now(UTC):%Y-%m-%d}"
    client = _client()
    if client:
        try:
            total = client.incrby(key, amount)
            client.expire(key, 2 * 86400)
            return total
        except redis.RedisError as e:
            logger.warning("Counter update failed: %s", e)
    with _lock:
        expires, value = _memory.get(key, (time.time() + 2 * 86400, 0))
        _memory[key] = (expires, value + amount)
        return value + amount


def get_daily(name):
    key = f"counter:{name}:{datetime.now(UTC):%Y-%m-%d}"
    client = _client()
    if client:
        try:
            return int(client.get(key) or 0)
        except redis.RedisError:
            return 0
    item = _memory.get(key)
    return item[1] if item else 0
