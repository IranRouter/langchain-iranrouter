"""Offline TDD test suite for langchain_iranrouter, RAG helpers, SVGs, and site."""

from __future__ import annotations

import io
import json
import os
import re
import sys
import unittest
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from langchain_iranrouter import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    IranRouterConfigError,
    IranRouterError,
    SafeRedirectHandler,
    build_chat_kwargs,
    build_embeddings_kwargs,
    chunk_text,
    cosine_similarity,
    create_chat_model,
    create_embeddings,
    explain_http_error,
    list_accessible_models,
    load_config,
    normalize_base_url,
    redact_secret,
    retrieve_top_k,
    validate_api_key,
    validate_model_id,
    validate_timeout,
)

BAD_BRAND_RE = re.compile("ایران[\u200c\u200d\u200e\u200f]+روتر|ایرانروتر")
REAL_IR_KEY_RE = re.compile(r"\bir-[A-Za-z0-9_-]{20,}\b")


class FakeHTTPResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200):
        super().__init__(body)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        return False


class ConfigAndSecurityTests(unittest.TestCase):
    def test_normalize_base_url_validates_https_loopback_and_suffixes(self):
        self.assertEqual(normalize_base_url(None), DEFAULT_BASE_URL)
        self.assertEqual(normalize_base_url("https://iranrouter.com/v1///"), DEFAULT_BASE_URL)
        self.assertEqual(normalize_base_url("http://127.0.0.1:8080/v1"), "http://127.0.0.1:8080/v1")
        self.assertEqual(normalize_base_url("http://localhost:8080/v1"), "http://localhost:8080/v1")
        self.assertEqual(normalize_base_url("http://[::1]:8080/v1"), "http://[::1]:8080/v1")

        for bad in (
            "http://iranrouter.com/v1",
            "ftp://iranrouter.com/v1",
            "https://user:pass@iranrouter.com/v1",
            "https://iranrouter.com/v1?a=1",
            "https://iranrouter.com/v1#frag",
            "https://iranrouter.com/v1\r\n",
            "https://iranrouter.com\\@evil.com/v1",
            "https://iranrouter.com/v1/chat/completions",
            "https://iranrouter.com/anthropic",
            "https://iranrouter.com",
            "https://iranrouter.com:99999/v1",
            "https://iranrouter.com/foo/../v1",
            "https://iranrouter.com/v1/.",
            "https://iran router.com/v1",
        ):
            with self.assertRaises(IranRouterConfigError, msg=bad):
                normalize_base_url(bad)

    def test_validate_api_key_and_redact_raw_and_encoded(self):
        self.assertEqual(validate_api_key("ir-unit-key"), "ir-unit-key")
        for bad in ("", "   ", "ir-a b", "ir-a\r\nX: 1", "sk-not-ir"):
            with self.assertRaises(IranRouterConfigError, msg=bad):
                validate_api_key(bad)

        secret = "ir-super+secret/token=987"
        safe = redact_secret(f"raw={secret} enc={urllib.parse.quote(secret, safe='')}", secret)
        self.assertNotIn(secret, safe)
        self.assertNotIn(urllib.parse.quote(secret, safe=""), safe)
        self.assertIn("[REDACTED]", safe)

    def test_load_config_redacts_api_key_in_repr(self):
        secret = "ir-hidden-config-key-123456"
        with mock.patch.dict(
            os.environ,
            {
                "IRANROUTER_API_KEY": secret,
                "IRANROUTER_BASE_URL": "https://iranrouter.com/v1",
                "IRANROUTER_MODEL": "",
            },
            clear=False,
        ):
            cfg = load_config()
        self.assertEqual(cfg.model, DEFAULT_MODEL)
        self.assertNotIn(secret, repr(cfg))
        self.assertNotIn("123456", repr(cfg))

    def test_explain_http_error_redacts_before_truncating(self):
        secret = "ir-secret-on-boundary-999"
        body = json.dumps({"error": {"code": "server_err", "message": "x" * 450 + secret}})
        msg = explain_http_error(500, body, api_key=secret)
        self.assertNotIn(secret[:8], msg)
        self.assertIn("[REDACTED]", msg)
        self.assertIn("model_plan_only", explain_http_error(403, '{"error":{"code":"model_plan_only"}}'))
        self.assertIn("401", explain_http_error(401, "{}"))
        self.assertIn("429", explain_http_error(429, "{}"))

    def test_validate_timeout_and_model_id_and_env_timeout(self):
        self.assertEqual(validate_timeout(15), 15.0)
        for bad_timeout in (True, False, 0, -1, float("nan"), float("inf"), "10"):
            with self.assertRaises(IranRouterConfigError, msg=str(bad_timeout)):
                validate_timeout(bad_timeout)  # type: ignore[arg-type]

        self.assertEqual(validate_model_id("deepseek/deepseek-v4-flash:free"), "deepseek/deepseek-v4-flash:free")
        for bad_model in ("", "   ", "bad\r\nmodel", 123):
            with self.assertRaises(IranRouterConfigError, msg=str(bad_model)):
                validate_model_id(bad_model)  # type: ignore[arg-type]

        with self.assertRaises(IranRouterConfigError):
            load_config({"IRANROUTER_API_KEY": "ir-unit-key", "IRANROUTER_TIMEOUT": "nan"})
        cfg = load_config({"IRANROUTER_API_KEY": "ir-unit-key", "IRANROUTER_TIMEOUT": "12.5"})
        self.assertEqual(cfg.timeout, 12.5)


class BuildersAndFactoryTests(unittest.TestCase):
    def test_build_chat_kwargs_and_factory_injection(self):
        kwargs = build_chat_kwargs(
            api_key="ir-unit-key",
            model="deepseek/deepseek-v4-flash",
            temperature=0.3,
            max_tokens=512,
            streaming=True,
            timeout=25.0,
        )
        self.assertEqual(kwargs["base_url"], DEFAULT_BASE_URL)
        self.assertEqual(kwargs["model"], "deepseek/deepseek-v4-flash")
        self.assertEqual(kwargs["api_key"], "ir-unit-key")
        self.assertEqual(kwargs["temperature"], 0.3)
        self.assertEqual(kwargs["max_tokens"], 512)
        self.assertTrue(kwargs["streaming"])

        with self.assertRaises(IranRouterConfigError):
            build_chat_kwargs(api_key="ir-unit-key", temperature=3.0)
        with self.assertRaises(IranRouterConfigError):
            build_chat_kwargs(api_key="ir-unit-key", max_tokens=0)
        with self.assertRaises(IranRouterConfigError):
            build_chat_kwargs(api_key="ir-unit-key", timeout=float("inf"))
        for protected in ("openai_api_key", "openai_api_base"):
            with self.assertRaises(IranRouterConfigError, msg=protected):
                build_chat_kwargs(api_key="ir-unit-key", **{protected: "override"})

        captured = {}

        def fake_cls(**kw):
            captured.update(kw)
            return ("FAKE_CHAT", kw)

        model = create_chat_model(api_key="ir-unit-key", model="deepseek/deepseek-v4-flash:free", model_cls=fake_cls)
        self.assertEqual(model[0], "FAKE_CHAT")
        self.assertEqual(captured["base_url"], DEFAULT_BASE_URL)

    def test_build_embeddings_kwargs_disables_ctx_length_check(self):
        kwargs = build_embeddings_kwargs(api_key="ir-unit-key", model="openai/text-embedding-3-small")
        self.assertEqual(kwargs["base_url"], DEFAULT_BASE_URL)
        self.assertFalse(kwargs["check_embedding_ctx_length"])

        emb = create_embeddings(
            api_key="ir-unit-key",
            model="openai/text-embedding-3-small",
            embeddings_cls=lambda **kw: kw,
        )
        self.assertEqual(emb["model"], "openai/text-embedding-3-small")


class ModelsClientTests(unittest.TestCase):
    def test_list_accessible_models_sorted_and_unique(self):
        payload = json.dumps({"data": [{"id": "z/m"}, {"id": "a/m"}, {"id": "a/m"}]}).encode()

        def opener(req, timeout):
            self.assertEqual(req.full_url, "https://iranrouter.com/v1/models")
            self.assertEqual(req.get_header("Authorization"), "Bearer ir-unit-key")
            self.assertGreater(timeout, 0)
            return FakeHTTPResponse(payload)

        ids = list_accessible_models(api_key="ir-unit-key", opener=opener)
        self.assertEqual(ids, ["a/m", "z/m"])

    def test_list_accessible_models_translates_http_error(self):
        def opener(_req, _timeout):
            raise urllib.error.HTTPError(
                url="https://iranrouter.com/v1/models",
                code=403,
                msg="Forbidden",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error":{"code":"model_plan_only","message":"drop :free"}}'),
            )

        with self.assertRaises(IranRouterError) as ctx:
            list_accessible_models(api_key="ir-secret-key-999", opener=opener)
        self.assertIn("model_plan_only", str(ctx.exception))
        self.assertNotIn("ir-secret-key-999", str(ctx.exception))

    def test_redirect_handler_blocks_downgrade_and_strips_auth(self):
        handler = SafeRedirectHandler()
        req = urllib.request.Request("https://iranrouter.com/v1/models", method="GET")
        req.headers["authorization"] = "Bearer ir-secret"
        with self.assertRaises(IranRouterError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://iranrouter.com/v1/models")
        with self.assertRaises(IranRouterError):
            handler.redirect_request(req, None, 302, "Found", {}, "file:///etc/passwd")

        redirected = handler.redirect_request(
            req,
            None,
            302,
            "Found",
            {},
            "//other.example.com/v1/models",
        )
        self.assertIsNotNone(redirected)
        self.assertEqual(redirected.full_url, "https://other.example.com/v1/models")
        self.assertFalse(any(k.lower() == "authorization" for k in redirected.headers))
        self.assertFalse(any(k.lower() == "authorization" for k in redirected.unredirected_hdrs))

        with self.assertRaises(IranRouterError):
            handler.redirect_request(req, None, 302, "Found", {}, "https://other.example.com/\r\nX: 1")


class RagHelpersTests(unittest.TestCase):
    def test_chunk_text_overlaps_and_handles_empty(self):
        self.assertEqual(chunk_text("   ", chunk_size=10, overlap=2), [])
        chunks = chunk_text("abcdefghij1234567890", chunk_size=10, overlap=3)
        self.assertEqual(chunks[0], "abcdefghij")
        self.assertTrue(chunks[1].startswith("hij"))
        with self.assertRaises(ValueError):
            chunk_text("abc", chunk_size=5, overlap=5)
        with self.assertRaises(ValueError):
            chunk_text("abc", chunk_size=True, overlap=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            retrieve_top_k([1.0], ["a"], [[1.0]], k=True)  # type: ignore[arg-type]

    def test_cosine_similarity_and_retrieve_top_k(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)

        with self.assertRaises(ValueError):
            cosine_similarity([1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            cosine_similarity([float("nan"), 0.0], [1.0, 0.0])

        docs = ["مستند اول درباره قیمت", "مستند دوم درباره کلید API", "مستند سوم درباره استریم"]
        vecs = [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]]
        top = retrieve_top_k([0.05, 0.99], docs, vecs, k=2)
        self.assertEqual(top[0][0], docs[1])
        self.assertEqual(len(top), 2)


class RepoVisualAndSecurityTests(unittest.TestCase):
    def test_all_svgs_are_valid_xml_without_scripts_or_external_urls(self):
        svgs = list((REPO_ROOT / "assets").glob("*.svg"))
        self.assertGreaterEqual(len(svgs), 5)
        for svg in svgs:
            text = svg.read_text(encoding="utf-8")
            ET.fromstring(text)
            self.assertNotIn("<script", text.lower(), f"Script tag in {svg}")
            cleaned = text.replace("http://www.w3.org/2000/svg", "")
            self.assertNotIn("http://", cleaned.lower(), f"External HTTP URL in {svg}")
            self.assertNotIn("https://", cleaned.lower(), f"External HTTPS URL in {svg}")

    def test_site_security_vazirmatn_favicon_and_brand(self):
        html = (REPO_ROOT / "site" / "index.html").read_text(encoding="utf-8")
        self.assertIn("Content-Security-Policy", html)
        self.assertIn("Vazirmatn", html)
        self.assertIn("favicon.svg", html)
        self.assertIn("architecture.svg", html)
        self.assertIn("rag-pipeline.svg", html)
        self.assertIn("comparison-chart.svg", html)
        self.assertIn("banner-fa.png", html)
        self.assertIn("architecture-fa.png", html)
        self.assertIn("rag-pipeline-fa.png", html)
        self.assertIn("comparison-chart-fa.png", html)
        self.assertIn("ایران روتر", html)
        self.assertNotIn("innerHTML", html)
        self.assertNotIn("document.write", html)
        self.assertNotIn("eval(", html)
        self.assertTrue((REPO_ROOT / "site" / "fonts" / "Vazirmatn-Variable.woff2").is_file())
        self.assertTrue((REPO_ROOT / "site" / "favicon.svg").is_file())

    def test_persian_png_assets_exist_and_referenced_in_readme(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        for name in (
            "banner-fa.png",
            "architecture-fa.png",
            "rag-pipeline-fa.png",
            "comparison-chart-fa.png",
        ):
            self.assertTrue((REPO_ROOT / "assets" / name).is_file(), f"Missing assets/{name}")
            self.assertTrue((REPO_ROOT / "site" / "assets" / name).is_file(), f"Missing site/assets/{name}")
            self.assertIn(name, readme, f"{name} not referenced in README.md")

    def test_no_zwnj_brand_or_real_secrets_anywhere(self):
        for path in REPO_ROOT.rglob("*"):
            if (
                ".git" in path.parts
                or "__pycache__" in path.parts
                or path.is_dir()
                or path.suffix in {".pyc", ".woff2", ".png"}
                or path.name in {"test_langchain_iranrouter.py", ".gitleaks.toml"}
            ):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(BAD_BRAND_RE.search(text), f"Use 'ایران روتر' with plain space in {path}")
            self.assertIsNone(REAL_IR_KEY_RE.search(text), f"Potential real API key in {path}")


if __name__ == "__main__":
    unittest.main()
