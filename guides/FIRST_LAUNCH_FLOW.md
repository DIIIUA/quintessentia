# First launch / Первый запуск

[Installation](INSTALLATION.md) · [Установка](INSTALLATION_RU.md) · [Current validation](../benchmarks/RELEASE_2_4_0.md)

```mermaid
flowchart TD
    Start[Desktop: First launch] --> Target[Choose Windows / WSL / Linux and CPU / CUDA]
    Target --> Library[Choose one model library]
    Library --> Verify[Verify packaged engine and uv checksums]
    Verify --> Python[Obtain isolated managed Python 3.12]
    Python --> Lock[Acquire shared installation lock]
    Lock --> Packages[Install this release's runtime dependencies]
    Packages --> Probe[Check CLI and selected compute backend]
    Probe -->|pass| Select[Use exact engine root and interpreter]
    Probe -->|failure| Retry[Read log / retry / choose another backend]
    Retry --> Target
    Select --> Model[Select local checkpoint or explicitly download test model]
    Model --> Generate[Generate up to 32 tokens and inspect report]
    Generate --> Server[Start supervised model server]
    Server --> Clients[Desktop / web chat / OpenAI-compatible client]
    Packages --> Cancel[Cancel own installation process]
    Cancel --> Retry
```

Existing installations and models are preserved. The library is outside versioned environments; listing, downloads and inference use the same path. Windows/WSL/Linux selections retain their respective interpreter and path settings. WSL is inspected without booting it for a native Windows launch.

Успех проверки окружения не означает успех генерации. Генерация не доказывает качество относительно оригинала или работу всех больших вариантов архитектуры. Эти результаты учитываются отдельно в матрице моделей и независимых teacher-forced проверках. Защита RAM/VRAM действует и после установки, во время работы сервера.
