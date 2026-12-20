<p align="center">
  <img src="./assets/icon.svg" width="60" height="60" alt="IranRouter icon">
</p>

<h1 align="center">langchain-iranrouter</h1>

<p align="center">
  <strong>اتصال امن، سریع و استاندارد LangChain به درگاه هوش مصنوعی ایران روتر (<a href="https://iranrouter.com/fa?utm_source=github&utm_medium=readme&utm_campaign=langchain-iranrouter">iranrouter.com</a>)</strong><br>
  Drop-in LangChain helpers, minimal Persian RAG utilities, security guards, and interactive docs for <a href="https://iranrouter.com/en?utm_source=github&utm_medium=readme&utm_campaign=langchain-iranrouter">IranRouter</a>.
</p>

<p align="center">
  <a href="https://iranrouter.github.io/langchain-iranrouter/"><img alt="Interactive Docs" src="https://img.shields.io/badge/Docs-iranrouter.github.io-27457f?style=flat-square"></a>
  <a href="https://iranrouter.com/fa?utm_source=github&utm_medium=readme&utm_campaign=langchain-iranrouter"><img alt="Official Site" src="https://img.shields.io/badge/Official-iranrouter.com-c7682b?style=flat-square"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-101829?style=flat-square">
  <img alt="Zero Core Dependencies" src="https://img.shields.io/badge/Core_Deps-Zero-176b43?style=flat-square">
  <img alt="License MIT" src="https://img.shields.io/badge/License-MIT-465268?style=flat-square">
</p>

<p align="center">
  <a href="#فارسی">راهنمای فارسی</a> ·
  <a href="#english">English Guide</a> ·
  <a href="https://iranrouter.github.io/langchain-iranrouter/">کدساز تعاملی (GitHub Pages)</a>
</p>

---

<div dir="rtl" id="فارسی">

## راهنمای فارسی

<p align="center">
  <img src="./assets/banner-fa.png" alt="بنر فارسی langchain-iranrouter با فونت وزیرمتن" width="100%">
</p>

پکیج **`langchain-iranrouter`** یک لایه کمکی تمیز، صفر-وابستگی و امن برای اتصال **LangChain** (`ChatOpenAI`، `OpenAIEmbeddings`، زنجیره‌های **LCEL**، ابزارهای `@tool`، خروجی ساختاریافته **Pydantic** و **RAG فارسی**) به درگاه رسمی **ایران روتر** ([iranrouter.com](https://iranrouter.com/fa?utm_source=github&utm_medium=readme&utm_campaign=langchain-iranrouter)) است.

با **ایران روتر** می‌توانید با یک کلید واحد `ir-` و پرداخت ریالی (بدون نیاز به کارت خارجی) به بیش از **۵۷۰ مدل هوش مصنوعی** دسترسی داشته باشید. تنها وب‌سایت رسمی ایران روتر [iranrouter.com](https://iranrouter.com/fa?utm_source=github&utm_medium=readme&utm_campaign=langchain-iranrouter) است.

### معماری و مسیر امن درخواست‌ها

<p align="center">
  <img src="./assets/architecture-fa.png" alt="نمودار معماری فارسی langchain-iranrouter با فونت وزیرمتن" width="100%">
</p>

### چرا `langchain-iranrouter`؟

| ویژگی | توضیح |
| --- | --- |
| **هسته صفر-وابستگی** | بخش‌های اعتبارسنجی، مدیریت خطا، `GET /v1/models` و شباهت کسینوسی فقط با کتابخانه استاندارد پایتون نوشته شده‌اند. |
| **گاردهای امنیتی پیش‌فرض** | الزام HTTPS (به‌جز loopback)، مسدودسازی CRLF و کاراکترهای کنترلی، رد تغییر مسیر ناامن و جلوگیری از بازنویسی `api_key` و `base_url` از طریق `**extra`. |
| **سانسور کلید در خطاها** | هم شکل خام و هم شکل URL-encoded کلید API قبل از کوتاه‌سازی پیام خطا سانسور می‌شود. |
| **سازگار با Embeddings** | مقدار `check_embedding_ctx_length=False` به‌صورت پیش‌فرض تنظیم می‌شود تا درگاه‌های سازگار با OpenAI بدون خطا کار کنند. |
| **راهنمای هوشمند ۴۰۳** | خطاهای `model_plan_only` و `model_not_in_free_tier` را مستقیم به توضیح عملی تبدیل می‌کند. |
| **تست آفلاین صفر-هزینه** | تمام تست‌های CI بدون ارسال درخواست پولی اجرا می‌شوند. |

### پایپ‌لاین حداقلی RAG فارسی

<p align="center">
  <img src="./assets/rag-pipeline-fa.png" alt="نمودار پایپ‌لاین فارسی RAG با فونت وزیرمتن" width="100%">
</p>

### ماتریس قابلیت‌ها و انتخاب مدل بر اساس پلن

<p align="center">
  <img src="./assets/comparison-chart-fa.png" alt="نمودار فارسی قابلیت‌ها و انتخاب مدل در ایران روتر با فونت وزیرمتن" width="100%">
</p>

### نصب و شروع سریع

```bash
# نصب هسته + پیش‌نیازهای LangChain
pip install -e ".[langchain]"

# تنظیم کلید از https://iranrouter.com
export IRANROUTER_API_KEY="ir-..."
export IRANROUTER_BASE_URL="https://iranrouter.com/v1"
```

```python
from langchain_iranrouter import create_chat_model

# پیش‌فرض پلن رایگان: deepseek/deepseek-v4-flash:free
# برای کلید شارژشده (پرداخت به ازای مصرف) پسوند :free را حذف کنید.
llm = create_chat_model(temperature=0.3, max_tokens=300)
print(llm.invoke("ایران روتر چیست؟").content)
```

### مثال‌های آماده اجرا

| فایل | سناریو |
| --- | --- |
| [`examples/basic_chat.py`](./examples/basic_chat.py) | گفتگوی ساده با `create_chat_model()` |
| [`examples/streaming_and_lcel.py`](./examples/streaming_and_lcel.py) | زنجیره `ChatPromptTemplate \| llm \| StrOutputParser()` با استریم |
| [`examples/tool_calling.py`](./examples/tool_calling.py) | فراخوانی ابزار `@tool` با حلقه محدودشده (`MAX_TOOL_ROUNDS`) |
| [`examples/rag_minimal.py`](./examples/rag_minimal.py) | پایپ‌لاین کامل RAG فارسی بدون نیاز به دیتابیس برداری خارجی |
| [`examples/structured_output.py`](./examples/structured_output.py) | خروجی ساختاریافته JSON با Pydantic و `with_structured_output()` |

> **نکته بسیار مهم درباره خطای ۴۰۳:**
> - اگر روی **پلن رایگان** هستید از پسوند `:free` مثل `deepseek/deepseek-v4-flash:free` استفاده کنید.
> - اگر کیف پول خود را شارژ کرده‌اید (**پرداخت به ازای مصرف**)، پسوند `:free` را بردارید تا خطای `403 model_plan_only` رخ ندهد.
> - برای **LangChain** نشانی پایه همیشه `https://iranrouter.com/v1` است (نشانی `/anthropic` فقط برای ابزارهایی مثل Claude Code است).

### صفحه تعاملی و کدساز آنلاین

برای ساخت کد آماده بر اساس سناریو و نوع پلن، مشاهده نمودارها به دو زبان فارسی و انگلیسی و محاسبه فرمولی هزینه توکن، به صفحه زیر سر بزنید:
**[https://iranrouter.github.io/langchain-iranrouter/](https://iranrouter.github.io/langchain-iranrouter/)**

</div>

---

<div id="english">

## English Guide

<p align="center">
  <img src="./assets/banner.svg" alt="langchain-iranrouter banner" width="100%">
</p>

**`langchain-iranrouter`** provides zero-core-dependency LangChain factory helpers, minimal pure-Python RAG utilities, strict URL/key/redirect security guards, and runnable examples for **[IranRouter](https://iranrouter.com/en?utm_source=github&utm_medium=readme&utm_campaign=langchain-iranrouter)** (`iranrouter.com`).

> `https://iranrouter.com` is the sole official IranRouter website.

### Architecture

<p align="center">
  <img src="./assets/architecture.svg" alt="langchain-iranrouter architecture diagram" width="100%">
</p>

### Request Flow

```mermaid
flowchart LR
  A["LangChain App\n(LCEL / @tool / RAG)"] --> B["langchain-iranrouter\nValidation & Redaction"]
  B -->|"HTTPS + Bearer ir-"| C["IranRouter Gateway\niranrouter.com/v1"]
  C --> D["GPT / o-series"]
  C --> E["Claude"]
  C --> F["Gemini / DeepSeek / 570+"]
```

### Minimal Persian RAG Pipeline

<p align="center">
  <img src="./assets/rag-pipeline.svg" alt="Minimal Persian RAG pipeline diagram" width="100%">
</p>

### Capabilities & Plan Routing

<p align="center">
  <img src="./assets/comparison-chart.svg" alt="Capability and plan routing matrix" width="100%">
</p>

### Installation & Quickstart

```bash
pip install -e ".[langchain]"
export IRANROUTER_API_KEY="ir-..."
python examples/basic_chat.py
```

```python
from langchain_iranrouter import create_chat_model, create_embeddings, list_accessible_models

# Free plan default: deepseek/deepseek-v4-flash:free
# Pay-as-you-go keys: drop ':free'
llm = create_chat_model(temperature=0.3, max_tokens=300)
embeddings = create_embeddings(model="openai/text-embedding-3-small")  # check_embedding_ctx_length=False

# Zero-token-cost read-only model discovery:
models = list_accessible_models()
```

### Offline Verification (Zero API Cost)

```bash
python3 -m py_compile langchain_iranrouter/*.py examples/*.py tests/*.py
python3 -m unittest discover -s tests -v
ruff check langchain_iranrouter examples tests
```

### Related IranRouter Open-Source Projects

- [IranRouter Portal](https://iranrouter.github.io/) — Browse all open-source repositories
- [IranRouter/examples](https://github.com/IranRouter/examples) — Python, Node.js, and Go SDK examples
- [IranRouter/ai-coding-setup](https://github.com/IranRouter/ai-coding-setup) — Cursor, Claude Code, opencode, Codex & Cline configs
- [IranRouter/telegram-ai-bot-template](https://github.com/IranRouter/telegram-ai-bot-template) — Production-ready Telegram AI assistant template
- [IranRouter/awesome-ai-iran](https://github.com/IranRouter/awesome-ai-iran) — Curated list of Persian & Iranian AI resources
- [IranRouter/n8n-nodes-iranrouter](https://github.com/IranRouter/n8n-nodes-iranrouter) — Community n8n node for IranRouter

### License

[MIT](./LICENSE) — © 2026 IranRouter | ایران روتر

</div>
