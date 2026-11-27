from datetime import datetime


def local_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def display_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, dict):
        for key in ("formatted", "content", "answer", "text"):
            if key in value:
                return str(value[key])
        if "value" in value and len(value) <= 3:
            return str(value["value"])
    return str(value)
