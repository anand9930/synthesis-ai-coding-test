from __future__ import annotations

import pytest

from q2_metaclass.solution import EmailPlugin, Plugin, SlackPlugin


def test_registry_has_concrete_only() -> None:
    assert set(Plugin.registry) >= {"email", "slack"}
    assert Plugin.registry["email"] is EmailPlugin
    assert Plugin.registry["slack"] is SlackPlugin
    assert "Plugin" not in Plugin.registry


def test_missing_kind_raises_typeerror() -> None:
    with pytest.raises(TypeError, match="kind"):
        class NoKind(Plugin):
            version = 1


def test_missing_version_raises_typeerror() -> None:
    with pytest.raises(TypeError, match="version"):
        class NoVersion(Plugin):
            kind = "no_version_plugin"


def test_wrong_type_kind_raises_typeerror() -> None:
    with pytest.raises(TypeError, match="kind"):
        class BadKind(Plugin):
            kind = 123
            version = 1


def test_duplicate_kind_raises_valueerror() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        class DupEmail(Plugin):
            kind = "email"
            version = 2


def test_from_dict_unknown_keys_sorted() -> None:
    with pytest.raises(ValueError, match=r"unknown keys.*\['bar', 'foo'\]"):
        EmailPlugin.from_dict({"smtp_host": "x", "port": 1, "foo": 2, "bar": 3})


def test_from_dict_valid_returns_instance() -> None:
    p = EmailPlugin.from_dict({"smtp_host": "smtp.example.com", "port": 587})
    assert isinstance(p, EmailPlugin)
    assert p.smtp_host == "smtp.example.com"
    assert p.port == 587
