from dataclasses import dataclass, field
from typing import Any

import yaml


@dataclass
class Config:
    backend: str
    model: str
    sampling: dict[str, Any] = field(default_factory=dict)
    offline: dict[str, Any] = field(default_factory=dict)
    online: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(
            backend=data["backend"],
            model=data["model"],
            sampling=data.get("sampling", {}),
            offline=data.get("offline", {}),
            online=data.get("online", {}),
        )
