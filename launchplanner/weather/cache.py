"""On-disk cache for weather API responses.

Every successful fetch is saved with its timestamp. Within the freshness window
(default 15 min) the saved copy is reused, so the APIs aren't hammered. If the
network is down (no cell signal at the field), the last saved copy is returned
and marked stale, and the UI shows how old it is. A forecast fetched at home
still works at the pad.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import requests

#: NWS asks for a User-Agent that identifies the application and, ideally, a contact.
#: Add your own contact in config/app.json; nothing personal is sent by default.
DEFAULT_USER_AGENT = "hpr-launch-planner/0.1 (personal launch planning tool)"


class WeatherError(RuntimeError):
    """A weather source couldn't be reached and nothing usable was cached. User-facing message."""


@dataclass
class Fetched:
    data: dict
    fetched_at: float      # unix time of the original download
    from_cache: bool
    stale: bool            # True when the network failed and an older copy was used
    url: str

    @property
    def age_s(self) -> float:
        return time.time() - self.fetched_at


class HttpCache:
    def __init__(self, directory: Path | str | None, user_agent: str = DEFAULT_USER_AGENT,
                 ttl_s: float = 900.0, timeout_s: float = 20.0, session=None):
        self.directory = Path(directory) if directory else None
        self.user_agent = user_agent or DEFAULT_USER_AGENT
        self.ttl_s = ttl_s
        self.timeout_s = timeout_s
        self.session = session or requests.Session()

    def _path(self, url: str, params: dict | None) -> Path | None:
        if self.directory is None:
            return None
        key = url + "?" + json.dumps(params or {}, sort_keys=True)
        return self.directory / (hashlib.sha1(key.encode()).hexdigest() + ".json")

    def _load(self, path: Path | None) -> dict | None:
        if path is None or not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def get_json(self, url: str, params: dict | None = None, accept: str = "application/geo+json",
                 offline: bool = False) -> Fetched:
        path = self._path(url, params)
        cached = self._load(path)
        now = time.time()
        if cached is not None:
            age = now - cached["fetched_at"]
            if offline or age < self.ttl_s:
                return Fetched(cached["data"], cached["fetched_at"], True, age >= self.ttl_s, url)
        if offline:
            raise WeatherError(f"Offline and no saved copy of {url}.")
        try:
            resp = self.session.get(url, params=params, timeout=self.timeout_s,
                                    headers={"User-Agent": self.user_agent, "Accept": accept})
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            if cached is not None:
                return Fetched(cached["data"], cached["fetched_at"], True, True, url)
            raise WeatherError(f"Couldn't reach {url.split('/')[2]}: {exc}") from exc
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"url": url, "params": params, "fetched_at": now, "data": data}), encoding="utf-8")
        return Fetched(data, now, False, False, url)

    def clear(self) -> int:
        if self.directory is None or not self.directory.exists():
            return 0
        files = list(self.directory.glob("*.json"))
        for f in files:
            f.unlink()
        return len(files)
