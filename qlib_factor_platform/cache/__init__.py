# -*- coding: utf-8 -*-
"""缓存模块"""

import os
import pickle
import hashlib
import time
from pathlib import Path
from typing import Any, Optional, Dict
import logging

logger = logging.getLogger(__name__)


class CacheManager:
    """简单的磁盘缓存管理器。"""

    def __init__(self, cache_dir: str = "./cache", expire_days: int = 7):
        self.cache_dir = Path(cache_dir).expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.expire_days = expire_days

    def _key_to_path(self, key: str) -> Path:
        h = hashlib.md5(key.encode()).hexdigest()
        return self.cache_dir / f"{h}.pkl"

    def get(self, key: str, category: str = "data") -> Optional[Any]:
        path = self._key_to_path(f"{category}_{key}")
        if not path.exists():
            return None
        # 检查过期
        if time.time() - path.stat().st_mtime > self.expire_days * 86400:
            path.unlink(missing_ok=True)
            return None
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None

    def set(self, key: str, value: Any, category: str = "data",
            description: str = "") -> None:
        path = self._key_to_path(f"{category}_{key}")
        try:
            with open(path, "wb") as f:
                pickle.dump(value, f)
        except Exception as e:
            logger.warning(f"缓存写入失败 {key}: {e}")

    def get_cache_info(self) -> Dict[str, Any]:
        files = list(self.cache_dir.glob("*.pkl"))
        total_size = sum(f.stat().st_size for f in files) / (1024 * 1024)
        expired = 0
        for f in files:
            if time.time() - f.stat().st_mtime > self.expire_days * 86400:
                expired += 1
        return {
            "cache_count": len(files),
            "total_size_mb": round(total_size, 2),
            "expired_count": expired,
        }

    def clear(self) -> None:
        for f in self.cache_dir.glob("*.pkl"):
            f.unlink(missing_ok=True)
