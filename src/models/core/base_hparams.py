from typing import Dict
from dataclasses import dataclass, asdict

@dataclass
class BaseHParams:
    def to_dict(self) -> Dict:
        return asdict(self)