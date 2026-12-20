# Contributing to `langchain-iranrouter`

Thank you for helping improve the open-source LangChain integration for **IranRouter (ایران روتر)**.

## Rules & Conventions

1. **Test-Driven Changes:** Add offline unit tests in `tests/test_langchain_iranrouter.py` for every bug fix or feature. Tests must never call paid API endpoints.
2. **Zero Runtime Dependencies:** Keep the core `langchain_iranrouter` package zero-dependency (standard library only). Optional packages (`langchain-openai`, `langchain-core`, `pydantic`) belong under `[project.optional-dependencies]`.
3. **Security Hygiene:**
   - Never commit real `ir-` API keys or `.env` files.
   - Always validate URLs (`normalize_base_url`), keys (`validate_api_key`), and timeouts (`validate_timeout`).
   - Redact raw and URL-encoded secrets before truncating error strings.
4. **Persian Spelling:** Always write **«ایران روتر»** with a regular space (never a ZWNJ).
5. **Visual Assets:** Every new diagram should include both English (`assets/<name>.svg`) and Persian Vazirmatn (`assets/<name>-fa.png` / `-fa.svg`) variants.

## Local Checks

```bash
python3 -m py_compile langchain_iranrouter/*.py examples/*.py tests/*.py
python3 -m unittest discover -s tests -v
ruff check langchain_iranrouter examples tests
```
