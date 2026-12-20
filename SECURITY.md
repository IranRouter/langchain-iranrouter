# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `langchain-iranrouter`, please **do not** open a public GitHub issue with exploit details or real credentials.

Report it responsibly through one of:
- GitHub Private Vulnerability Reporting (Security tab of this repository), or
- The official contact page on [iranrouter.com](https://iranrouter.com/fa/contact).

Please include steps to reproduce and the affected version or commit.

## Security Design Summary

- Enforces HTTPS for non-loopback `IRANROUTER_BASE_URL` values.
- Rejects embedded URL credentials, query strings, fragments, backslashes, and CRLF/control characters.
- Validates `IRANROUTER_API_KEY` (`ir-` prefix, no whitespace/control characters) and redacts both raw and URL-encoded forms before error truncation.
- Blocks HTTPS-to-HTTP and non-HTTP(S) redirects and strips `Authorization` headers across origins in `SafeRedirectHandler`.
- Keeps CI completely offline with zero-cost unit tests and SHA256-verified `gitleaks` secret scanning.
