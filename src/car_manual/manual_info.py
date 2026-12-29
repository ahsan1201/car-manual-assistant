"""What a manual covers, so the assistant can say what it does not know."""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from car_manual.config import DATA_DIR

INFO_PATH = DATA_DIR / "raw" / "manual.toml"  # ignored by Git: it names the car


@dataclass(frozen=True)
class ManualInfo:
    covers: str
    not_covered: tuple[str, ...] = ()

    def uncovered_word(self, question: str) -> str | None:
        """Return the first word or phrase in the question that the manual does not cover."""
        for phrase in self.not_covered:
            # "high voltage" also matches "high-voltage", and "hybrid" matches "hybrids".
            words = map(re.escape, re.split(r"[\s-]+", phrase))
            if re.search(rf"\b{r'[\s-]*'.join(words)}s?\b", question, re.IGNORECASE):
                return phrase
        return None


SAMPLE_INFO = ManualInfo(
    covers="Lumo Breeze City and Touring models (an invented car)",
    not_covered=("diesel",),
)


def load_manual_info(sample: bool = False, path: Path = INFO_PATH) -> ManualInfo:
    if sample:
        return SAMPLE_INFO
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Create it with a line such as:\n"
            'covers = "2020 Example Car, gasoline models"'
        )
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return ManualInfo(data["covers"], tuple(data.get("not_covered", [])))
