from __future__ import annotations

import inspect


def from_dict(cls, data: dict):
    params = set(inspect.signature(cls.__init__).parameters) - {"self"}
    unknown = sorted(set(data) - params)
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}.from_dict: {unknown}")
    return cls(**data)


class AutoRegister(type):
    def __new__(mcs, name, bases, namespace):
        cls = super().__new__(mcs, name, bases, namespace)
        if name == "Plugin":
            return cls

        kind = namespace.get("kind")
        version = namespace.get("version")
        if not isinstance(kind, str):
            raise TypeError(f"{name}.kind must be a str class attribute")
        if not isinstance(version, int):
            raise TypeError(f"{name}.version must be an int class attribute")
        if kind in Plugin.registry:
            raise ValueError(f"duplicate plugin kind: {kind!r}")

        cls.from_dict = classmethod(from_dict)
        Plugin.registry[kind] = cls
        return cls


class Plugin(metaclass=AutoRegister):
    registry = {}


class EmailPlugin(Plugin):
    kind = "email"
    version = 1

    def __init__(self, smtp_host: str, port: int) -> None:
        self.smtp_host = smtp_host
        self.port = port


class SlackPlugin(Plugin):
    kind = "slack"
    version = 1

    def __init__(self, webhook_url: str) -> None:
        self.webhook_url = webhook_url
