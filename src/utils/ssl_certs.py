from __future__ import annotations

import os
import ssl
import subprocess
import sys
import tempfile
from pathlib import Path

_CONFIGURED = False
_BUNDLE_PATH: Path | None = None
_ORIGINAL_CREATE_DEFAULT_CONTEXT = ssl.create_default_context


def configure_ssl_for_corporate_proxy() -> Path | None:
    """Build a certifi + OS-keychain CA bundle and point SSL env vars at it.

    Safe to call more than once. Does not override SSL_CERT_FILE if the
    user already set one.

    Returns:
        Path to the combined PEM bundle, or None if certifi is unavailable.
    """
    global _BUNDLE_PATH, _CONFIGURED
    if not _CONFIGURED:
        _BUNDLE_PATH = _build_bundle()
        _relax_openssl_strict_ca_flags()
        _CONFIGURED = True

    if _BUNDLE_PATH is None:
        return None
    for name in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        if not os.environ.get(name):
            os.environ[name] = os.environ.get("SSL_CERT_FILE") or str(_BUNDLE_PATH)
    return Path(os.environ["SSL_CERT_FILE"])


def _build_bundle() -> Path | None:
    try:
        import certifi
    except ImportError:
        return None

    pem_parts = [Path(certifi.where()).read_text(encoding="utf-8", errors="replace")]
    if sys.platform == "darwin":
        pem_parts.extend(_export_macos_keychain_certs())
    payload = "\n".join(pem_parts)

    # Serverless images (Vercel) are read-only outside the temp dir.
    for cache_dir in (Path(__file__).resolve().parents[2] / "data" / "processed", Path(tempfile.gettempdir())):
        bundle_path = cache_dir / "combined-ca-bundle.pem"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            # Atomic replace: concurrent processes may be loading the bundle while we rebuild it.
            tmp_path = bundle_path.with_suffix(f".{os.getpid()}.tmp")
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, bundle_path)
            return bundle_path
        except OSError:
            continue
    return None


def _relax_context(ctx: ssl.SSLContext) -> ssl.SSLContext:
    if hasattr(ssl, "VERIFY_X509_STRICT"):
        ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
    if hasattr(ssl, "VERIFY_X509_PARTIAL_CHAIN"):
        ctx.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
    return ctx


def _relax_openssl_strict_ca_flags() -> None:
    """Keep TLS verify on, but allow corporate CAs that fail OpenSSL 3 strict checks."""

    def create_default_context(*args, **kwargs):  # type: ignore[no-untyped-def]
        return _relax_context(_ORIGINAL_CREATE_DEFAULT_CONTEXT(*args, **kwargs))

    ssl.create_default_context = create_default_context  # type: ignore[method-assign]
    ssl._create_default_https_context = create_default_context  # type: ignore[attr-defined]

    # requests/urllib3 (LangSmith SDK) build their own contexts and re-add the strict flag on 3.13+.
    try:
        import urllib3.connection
        import urllib3.util.ssl_
    except ImportError:
        return
    original = urllib3.util.ssl_.create_urllib3_context

    def create_urllib3_context(*args, **kwargs):  # type: ignore[no-untyped-def]
        return _relax_context(original(*args, **kwargs))

    urllib3.util.ssl_.create_urllib3_context = create_urllib3_context
    urllib3.connection.create_urllib3_context = create_urllib3_context  # type: ignore[attr-defined]
    try:
        import requests.adapters

        preloaded = getattr(requests.adapters, "_preloaded_ssl_context", None)
        if isinstance(preloaded, ssl.SSLContext):
            _relax_context(preloaded)
    except ImportError:
        pass


def _export_macos_keychain_certs() -> list[str]:
    keychains = [
        "/Library/Keychains/System.keychain",
        "/System/Library/Keychains/SystemRootCertificates.keychain",
        str(Path.home() / "Library/Keychains/login.keychain-db"),
    ]
    exported: list[str] = []
    for keychain in keychains:
        if not Path(keychain).exists():
            continue
        try:
            result = subprocess.run(
                ["security", "find-certificate", "-a", "-p", keychain],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0 and "BEGIN CERTIFICATE" in result.stdout:
            exported.append(result.stdout)
    return exported
