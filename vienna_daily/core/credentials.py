"""Credentials of external services: only from .env or the Windows Credential Manager
(keyring, service "vienna-daily", user = the credential's name), never from YAML.

Values never appear in a repr, a log line, an error message or publish.db: Credentials hides
them, and redact() removes them from any text core is about to store or show.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType

from vienna_daily.core.config import Config

KEYRING_SERVICE = "vienna-daily"

KeyringGet = Callable[[str, str], "str | None"]


class CredentialError(Exception):
    """A credential is missing or the credential store could not be read (no value shown)."""


def _keyring_get(service: str, name: str) -> str | None:
    import keyring
    from keyring.errors import KeyringError

    try:
        return keyring.get_password(service, name)
    except KeyringError as exc:
        raise CredentialError(
            f"The Windows Credential Manager could not be read for '{name}' ({type(exc).__name__})"
        ) from None


def read_credential(config: Config, name: str, keyring_get: KeyringGet = _keyring_get) -> str:
    """The credential `name`: from .env first, else from the keyring. Fails naming only the
    credential, never a value."""
    value = (config.secrets.get(name) or "").strip()
    if not value:
        value = (keyring_get(KEYRING_SERVICE, name) or "").strip()
    if not value:
        raise CredentialError(
            f"Credential '{name}' is not set: put it in .env or in the Windows Credential "
            f"Manager (service '{KEYRING_SERVICE}', user '{name}')"
        )
    return value


class Credentials:
    """Read-only credentials handed to a plugin. Values are reachable only by name."""

    def __init__(self, values: Mapping[str, str]) -> None:
        self._values = MappingProxyType(dict(values))

    def __getitem__(self, name: str) -> str:
        try:
            return self._values[name]
        except KeyError:
            raise CredentialError(f"Credential '{name}' was not declared by the plugin") from None

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._values))

    def __repr__(self) -> str:
        return f"Credentials({', '.join(self.names())}; values hidden)"

    __str__ = __repr__

    def redact(self, text: str) -> str:
        return redact(text, self._values.values())


def redact(text: str, secrets: Iterable[str]) -> str:
    """`text` with every secret value replaced by ***."""
    for secret in sorted((s for s in secrets if s), key=len, reverse=True):
        text = text.replace(secret, "***")
    return text
