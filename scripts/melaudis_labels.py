from __future__ import annotations
import re
from dataclasses import asdict, dataclass
from pathlib import Path

# Regular expression patterns for parsing MELAUDIS filenames.
# These patterns are used to identify:
# - vehicle counts
# - traffic status
# - vehicle types
COUNT_PATTERN = re.compile(r"^(1V|2V|3V|NOV)$", re.IGNORECASE)

TRAFFIC_STATUS_TOKENS = {
    "FF",
    "TJN",
    "TJF",
    "IDLING",
}

VEHICLE_TYPE_PATTERNS = {
    "Bic": re.compile(r"^Bic", re.IGNORECASE),
    "MC": re.compile(r"^MC", re.IGNORECASE),
    "Car": re.compile(r"^Car", re.IGNORECASE),
    "Bus": re.compile(r"^Bus", re.IGNORECASE),
    "Truck": re.compile(r"^Truck", re.IGNORECASE),
    "Tram": re.compile(r"^Tram", re.IGNORECASE),
}

# Data class for storing parsed MELAUDIS labels.
@dataclass(frozen=True)
class MelaudisLabels:
    filename: str
    is_background: bool
    vehicle_present: int | None
    vehicle_count: int | None
    count_label: str
    traffic_status: str
    vehicle_types: tuple[str, ...]
    parse_ok: bool
    parse_warnings: tuple[str, ...]

    def to_dict(self) -> dict:
        result = asdict(self)
        result["vehicle_types"] = "|".join(self.vehicle_types)
        result["parse_warnings"] = "|".join(self.parse_warnings)
        return result


def tokenize_filename(path: str | Path) -> list[str]:
    """Split a filename into normalized alphanumeric tokens."""
    file_path = Path(path)
    return [
        token
        for token in re.split(r"[^A-Za-z0-9]+", file_path.stem)
        if token
    ]


def parse_melaudis_labels(path: str | Path) -> MelaudisLabels:
    """
    A ``NoV`` token is treated as ambiguous for vehicle-count training.
    It describes no vehicle passing at that moment, but the recording is not
    necessarily equivalent to a normal background recording. Therefore,
    ``vehicle_count`` is left as ``None`` rather than forced to zero or one.
    """
    file_path = Path(path)
    tokens = tokenize_filename(file_path)
    upper_tokens = [token.upper() for token in tokens]
    path_upper = str(file_path).replace("\\", "/").upper()

    is_background = (
        "MELAUDIS_BG" in path_upper
        or "BG" in upper_tokens
        or "/BG/" in path_upper
    )

    warnings: list[str] = []

    count_token = next(
        (
            token.upper()
            for token in tokens
            if COUNT_PATTERN.fullmatch(token)
        ),
        "",
    )

    # Determine vehicle count and count label based on the count token and background status.
    if is_background:
        vehicle_count: int | None = 0
        count_label = "BG"
    elif count_token in {"1V", "2V", "3V"}:
        vehicle_count = int(count_token[0])
        count_label = count_token
    elif count_token == "NOV":
        vehicle_count = None
        count_label = "NoV"
        warnings.append("NoV excluded from vehicle-count training")
    else:
        vehicle_count = None
        count_label = ""
        warnings.append("missing vehicle-count token")

    status_token = next(
        (
            token
            for token in tokens
            if token.upper() in TRAFFIC_STATUS_TOKENS
        ),
        "",
    )

    # Determine traffic status based on the status token and background status.
    if is_background:
        traffic_status = "BG"
    elif status_token.upper() == "IDLING":
        traffic_status = "Idling"
    else:
        traffic_status = status_token.upper()

    if not is_background and not traffic_status:
        warnings.append("missing traffic-status token")

    vehicle_types = tuple(
        vehicle_type
        for vehicle_type, pattern in VEHICLE_TYPE_PATTERNS.items()
        if any(pattern.search(token) for token in tokens)
    )

    # Determine the binary vehicle-detection target.
    #
    # 0    = background recording
    # 1    = one or more labeled vehicles
    # None = ambiguous or unsuitable for the initial binary baseline
    if is_background:
        vehicle_present: int | None = 0
    elif count_token in {"1V", "2V", "3V"}:
        vehicle_present = 1
    elif count_token == "NOV":
        vehicle_present = None
        warnings.append("NoV excluded from vehicle-detection training")
    elif vehicle_types:
        vehicle_present = 1
    else:
        vehicle_present = None
        warnings.append("missing vehicle-presence label")

    parse_ok = is_background or bool(traffic_status)

    return MelaudisLabels(
        filename=file_path.name,
        is_background=is_background,
        vehicle_present=vehicle_present,
        vehicle_count=vehicle_count,
        count_label=count_label,
        traffic_status=traffic_status,
        vehicle_types=vehicle_types,
        parse_ok=parse_ok,
        parse_warnings=tuple(warnings),
    )
