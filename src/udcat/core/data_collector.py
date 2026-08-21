# common.data_collector: Base data collector class for per-module metrics collection (EdgeSentinel, 2026-07-21)
from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseDataCollector(ABC):
    # 所有模块数据采集器的基类，必须实现collect()方法。

    @abstractmethod
    def collect(self) -> Dict[str, Any]:
        # Return all metrics for this module as a flat dict with namespace prefix. Returns flat dict with namespaced keys, e.g. {"perception_confidence": 0.87}
        raise NotImplementedError
