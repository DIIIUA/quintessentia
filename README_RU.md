<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="assets/github/hero-ru-mobile.svg">
    <img src="assets/github/hero-ru.svg" width="100%" alt="Quintessentia — большие модели на вашем компьютере. Локальный движок и настольный интерфейс.">
  </picture>
</p>

<p align="center"><strong>Локальный ИИ с использованием GPU, RAM и диска. Единый интерфейс для работы.</strong></p>

<p align="center">
  <a href="https://github.com/DIIIUA/quintessentia/releases/latest"><strong>Скачать Desktop</strong></a> ·
  <a href="#запуск-движка">Запуск движка</a> ·
  <a href="MODEL_SUPPORT.md">Поддержка моделей</a> ·
  <a href="guides/ENGINE_REFERENCE.md">Документация</a> ·
  <a href="README.md">English</a>
</p>

<p align="center">
  <a href="https://github.com/DIIIUA/quintessentia/releases/latest"><img src="https://img.shields.io/github/v/release/DIIIUA/quintessentia?color=5fb3a8&amp;label=release" alt="Последний релиз"></a>
  <a href="https://github.com/DIIIUA/quintessentia/actions/workflows/cpu-contract.yml?query=branch%3Amain"><img src="https://github.com/DIIIUA/quintessentia/actions/workflows/cpu-contract.yml/badge.svg?branch=main" alt="Проверки CPU в main"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-b6c7dc" alt="Лицензия Apache 2.0"></a>
</p>

Quintessentia объединяет **локальный движок** для поддерживаемых языковых моделей Hugging Face и GGUF и **настольный интерфейс Windows / Linux**. Веса остаются в видеопамяти, когда помещаются; остальные слои и выбранные эксперты подвозятся по мере необходимости. Работать можно через Desktop, двуязычную CLI, веб-чат или OpenAI-совместимый клиент.

## От выбора модели до разговора — в одном окне

![Quintessentia Desktop 2.3.0: папки чатов, разговор, управление моделью и навигация](assets/github/desktop-chat.png)

<sub>Текущий интерфейс Desktop, снятый с исходников релиза с демонстрационным диалогом. Это не ответ модели и не замер производительности. Интерфейс переключается на русский язык.</sub>

| Работа с моделями | Организация работы | Подключение инструментов |
|:--|:--|:--|
| Локальный каталог, скачивание с Hugging Face, параметры исполнения и запуск сервера. | Поиск и ветвление диалогов, папки, редактирование контекста, экспорт и резервные копии. EN / RU, тёмная и светлая темы. | Агентные инструменты с подтверждениями, MCP, навыки и декларативные плагины. Подключаемые зрение, речь и ComfyUI. |

В нативном приложении есть подтверждения инструментов и журнал запросов. Медиафункциям нужны настроенные внешние сервисы; поддержка языковой части модели не означает поддержку локального зрения. [Возможности и ограничения Desktop →](desktop/README.md)

<details>
<summary><strong>Посмотреть панель интеграций</strong></summary>

![Workbench: настройки агента, MCP, навыки и внешние сервисы](assets/github/desktop-workbench.png)

<sub>Настоящий интерфейс с демонстрационными настройками. Снимок не подтверждает выполнение нативных инструментов или запросов к внешним сервисам.</sub>

</details>

### Два режима генерации

**Original** включён по умолчанию. Экспериментальный **Develop** проверяет некоторые явно заданные условия до принятия следующего токена. Если предложение модели противоречит условию, движок может запросить у неё отдельное продолжение. В остальных случаях сохраняется обычная генерация. Включение в `chat` и `serve` через `--relation-mode develop`. [Условия работы, цена и проверка](guides/EXECUTION_FEEDBACK_RU.md).

Для экспериментальной перепроверки коротких ответов в свободном разговоре задайте `QUINTESSENTIA_OPEN_REVIEW=selective` до запуска Develop. Проверка задерживает выдачу и сама может ошибаться. [Условия замены ответа](guides/EXECUTION_FEEDBACK_RU.md#open-review).

## Скачать Desktop

| Платформа | Установщики v2.7.0 |
|:--|:--|
| **Windows x64** | [Установщик .exe](https://github.com/DIIIUA/quintessentia/releases/download/v2.7.0/Quintessentia_2.7.0_x64-setup.exe) · [MSI](https://github.com/DIIIUA/quintessentia/releases/download/v2.7.0/Quintessentia_2.7.0_x64_en-US.msi) |
| **Linux x86_64** | [AppImage](https://github.com/DIIIUA/quintessentia/releases/download/v2.7.0/Quintessentia_2.7.0_amd64.AppImage) · [Debian / Ubuntu](https://github.com/DIIIUA/quintessentia/releases/download/v2.7.0/Quintessentia_2.7.0_amd64.deb) · [RPM](https://github.com/DIIIUA/quintessentia/releases/download/v2.7.0/Quintessentia-2.7.0-1.x86_64.rpm) |

**Первый запуск устанавливает движок.** Выберите Windows, WSL или Linux, CPU/CUDA и папку моделей. Desktop загрузит отдельный Python, установит движок этого релиза, проверит вычисления и предложит небольшую проверочную модель 135M. Для зависимостей нужен интернет; системный Python настраивать не требуется. Готовые локальные и удалённые движки тоже можно подключать. [Установка и первый запуск →](guides/INSTALLATION_RU.md) [Состав релиза и контрольные суммы →](https://github.com/DIIIUA/quintessentia/releases/tag/v2.7.0)

**Python API** · [Проверяемый короткий ответ](guides/VERIFIED_OUTCOME_RU.md) позволяет приложению подтвердить одно значение сразу после префилла. Обычный чат работает как прежде.

<details>
<summary><strong>Посмотреть первый запуск</strong></summary>

![Помощник первого запуска: установка движка и проверка модели](assets/github/desktop-setup.png)

<sub>Интерфейс из исходников релиза с имитацией нативного моста. Настоящая установка и генерация проверяются отдельно; снимок их не подтверждает. Интерфейс также доступен на русском.</sub>

</details>

## Модель может быть больше своей рабочей памяти

<picture>
  <source media="(max-width: 640px)" srcset="assets/github/engine-flow-mobile.svg">
  <img src="assets/github/engine-flow.svg" width="100%" alt="Веса с диска поступают в общий рабочий бюджет GPU и повторно используемую RAM; результат доступен Desktop, CLI и API">
</picture>

- **Читать необходимое.** Поддерживаемые тензоры и срезы выбранных экспертов читаются по запросу. Исходный чекпойнт не изменяется; вторая полная копия модели не требуется.
- **Восстанавливать постепенно.** Q1-кубы содержат битовые плоскости. Активная глубина `k` определяет точность восстановления весов. Малое число плоскостей даёт приближение; добавление плоскостей уточняет его, но не возвращает информацию, потерянную при исходном квантовании.
- **Подстраиваться под машину.** Движок замеряет свободную VRAM, учитывает веса и KV / рекуррентные состояния, использует GPU, повторно используемый пул RAM и диск в пределах бюджета. Основной путь V4 использует общий бюджет GPU для резидентных и подготавливаемых данных; старые режимы стриминга доступны отдельно.
- **Ускорять там, где поддерживается.** Собственные CUDA-ядра NVRTC, кэши и заблаговременная доставка; нативный MTP при наличии совместимой головы в чекпойнте. Доступно исполнение только на CPU. Выигрыш зависит от модели, контекста и ввода-вывода.

Это экспериментальный движок с результатами по конкретным чекпойнтам. Для отдельных операций всё равно нужна рабочая память. [Форматы, управление и планирование памяти →](guides/ENGINE_REFERENCE.md)

## Запуск движка

Используйте **Python 3.12**. Для CUDA рекомендованы Linux / WSL 2; доступны нативный Windows и CPU. Закреплённая конфигурация использует PyTorch 2.14.1 и колёса CUDA 12.6.

<details>
<summary><strong>Linux / WSL 2 — установка из исходников</strong></summary>

```bash
git clone https://github.com/DIIIUA/quintessentia.git
cd quintessentia
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install -r installer/runtime-requirements.txt
./quint --lang ru
```

</details>

<details>
<summary><strong>Windows — установка нативного движка</strong></summary>

```powershell
git clone https://github.com/DIIIUA/quintessentia.git
cd quintessentia
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r installer/runtime-requirements.txt
.\quint.cmd --lang ru
```

</details>

Из корня репозитория скачайте чекпойнт, посмотрите каталог и запустите API:

```bash
./quint download https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
./quint models
./quint serve --model 1 --port 8787
```

В нативной Windows замените `./quint` на `.\quint.cmd`. Скачивание автоматически адаптирует поддерживаемые веса и выполняет первый проверочный проход, если не задан `--no-verify`. Это проверка запуска, а не качества модели.

В Desktop укажите `http://127.0.0.1:8787`; в OpenAI-совместимом клиенте — `http://127.0.0.1:8787/v1`. У сервера есть встроенный веб-чат. Для доступа с других устройств используйте `--require-auth`; адрес для объявления в LAN задаётся через `--advertise-host`. [CLI, API и авторизация →](guides/ENGINE_REFERENCE.md#lan-server)

## Поддержка проверяется по чекпойнту

Есть адаптеры для плотных трансформеров и отдельных MoE, MLA, SSM и гибридных архитектур. Входные форматы — поддерживаемые кодировки **Hugging Face safetensors** и **обычного / разделённого GGUF** с адаптацией по запросу.

| Документ | Что в нём |
|:--|:--|
| [Матрица моделей](MODEL_SUPPORT_RU.md) | Результаты чекпойнтов, распознаваемые адаптеры, ошибки и границы проверок. |
| [Сравнение с оригиналом](benchmarks/quality_reference_20261129.json) | Качество относительно независимого BF16-эталона, происхождение весов и ограничения. |
| [История изменений](CHANGELOG.md) | Изменения поведения и даты замеров. |

В мультимодальных чекпойнтах движок исполняет только поддерживаемую языковую часть. Pickle `.bin` и `trust_remote_code` не входят в проверенную область. В новой [переписи 45 чекпойнтов](MODEL_SUPPORT_RU.md) 39 генерировали токены; один из них не дошёл до финального ответа в коротком лимите. Ещё шесть явно отклонены. Запуск и качество учитываются отдельно.

## Точность сверяется с оригиналом

Две проверки отвечают на разные вопросы. Сравнение одного движка с оптимизацией и без неё проверяет **внутреннюю согласованность**. Сравнение с исходной моделью проверяет **качество восстановления**. Нужны обе.

Один ограниченный пример: **Qwythos-9B-v2**, независимый BF16-эталон, одинаковые токены двух последовательностей EN / RU через teacher forcing, **254 предсказания**, **29 ноября 2026 года**:

| Активные плоскости¹ | KL ↓ | Совпадение top-1 ↑ | Perplexity движка | Perplexity эталона |
|:--|--:|--:|--:|--:|
| `k=5` | 0.013603 | 88.98% | 17.6178 | 17.3501 |
| `k=8` | 0.004366 | 96.06% | 17.2965 | 17.3501 |

<sub>¹ `root_bits=8`, глубина головы равна `k`. Короткие последовательности не задают универсальный порог качества; более низкая perplexity на такой выборке не доказывает превосходство над оригиналом. Происхождение весов проверено на 28 срезах матриц, не на каждом байте. Для GPT-OSS и Huihui завершены отдельные короткие сравнения с исходным квантованным GGUF, а не авторским BF16; см. [новые результаты](benchmarks/RELEASE_2_4_0_RU.md).</sub>

В [том же файле результатов](benchmarks/quality_reference_20261129.json) отдельно записан **короткий HTTP-прогон**: 55.34 ток/с на decode и 22.37 ток/с за весь запрос на тестовой машине. Это не длинный контекст и не замер скорости `k=8`. Старые пиковые скорости сохранены в датированных [отчётах](benchmarks/).

## Карта проекта

| Использование | Устройство | Разработка |
|:--|:--|:--|
| [Desktop](desktop/README.md) | [Справочник движка](guides/ENGINE_REFERENCE.md) | [Состав релиза Desktop](benchmarks/RELEASE_2_4_0_RU.md) |
| [Матрица моделей](MODEL_SUPPORT_RU.md) | [Пул RAM](HOST_RAM_POOL_RU.md) | [Проверки CPU](.github/workflows/cpu-contract.yml) |
| [Скачать](https://github.com/DIIIUA/quintessentia/releases) | [Граф знаний · 28 ноября](GRAPHIFY_CURRENT_RU.md) | [Сообщить об ошибке](https://github.com/DIIIUA/quintessentia/issues) |

## Лицензия и истоки

Автор — **Антон / DIIIUA**. [Apache-2.0](LICENSE). Quintessentia — независимый проект, выросший из идей **[AirLLM](https://github.com/lyogavin/airllm)** и **[Colibrì](https://github.com/JustVugg/colibri)**. Благодарим авторов и участников обоих проектов; упоминание не означает их одобрения. [NOTICE](NOTICE) · [Графика](assets/README.md) · [Поддержать разработку](https://buymeacoffee.com/silentfish)
