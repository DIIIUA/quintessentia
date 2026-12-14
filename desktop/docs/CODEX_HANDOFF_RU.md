# Quintessentia Desktop — передача Кодексу (от Claude, 2026-11-29)

> Историческая передача Claude сохранена. Актуальный состав и границы 2.3.0: [RELEASE_2_3_0_RU.md](RELEASE_2_3_0_RU.md); список функций обновлён в FEATURES_FROM_FORGEMIND_RU.md. Версия 0.1.0 и шаблонные иконки ниже описывают состояние до этой работы.

Интерфейс (папка `desktop/`) делала Claude; движок ваш с Антоном. Дальше: синхронизировать версии
и сделать релиз. Подробности сборки и проверок — `DESKTOP_HANDOFF_RU.md`; что сделано и что осталось
по функциям — `FEATURES_FROM_FORGEMIND_RU.md`; предложения по движку §1–6 — `ENGINE_CHANGES_PROPOSED_RU.md`
(вы их уже сделали, `DESKTOP_ENGINE_CONTRACT_RU.md`).

## 1. Где что лежит

| Что | Где |
|---|---|
| **Источник** (правки делать здесь) | `D:\Quintessentia Storage\Quintessentia\desktop\` — внутри рабочей копии репозитория `DIIIUA/quintessentia` |
| Linux-копия для сборки | WSL: `~/quintessentia-desktop` (rsync из источника; не репозиторий, правки там не делать) |
| Движок в WSL | `~/quintessentia` (python: `/home/anton/ai_venv/bin/python`) |
| Готовая программа Windows | `desktop\src-tauri\target\debug\quintessentia-desktop.exe` |
| Готовая программа Linux | `~/quintessentia-desktop/src-tauri/target/debug/quintessentia-desktop` |
| Данные программы (чаты) | Windows `%APPDATA%\dev.silentfish.quintessentia\store\`, Linux `~/.local/share/dev.silentfish.quintessentia/store/` |

В git: `desktop/` целиком, **кроме** `node_modules`, `dist`, `src-tauri/target`, `build_log*.txt` (уже в `.gitignore`).
Ничего не коммитилось и не пушилось — это решение Антона.

## 2. Синхронизация между версиями

Код один для Windows и Linux (Tauri 2 + React/TS), различия — внутри кода (`cfg!(windows)`, `defaultLaunchMode()`).
Синхронизировать нужно только копии файлов:

```bash
# источник → Linux-копия в WSL, затем сборка
rsync -a --delete --exclude node_modules --exclude src-tauri/target --exclude dist --exclude 'build_log*.txt' \
  "/mnt/d/Quintessentia Storage/Quintessentia/desktop/" ~/quintessentia-desktop/
cd ~/quintessentia-desktop && sed -i 's/\r$//' build-linux.sh && ./build-linux.sh
```

После `git pull` на другом компьютере: `npm ci` в `desktop/` и сборка (ниже).

## 3. Сборка

- **Windows:** `desktop\build-debug.cmd` (MSVC из `D:\VS\BuildTools2022` — копии VS на C: сломаны). Лёгкий режим
  по умолчанию (2 потока); `set CARGO_BUILD_JOBS=0` — полная скорость. Перед сборкой закрыть программу
  (exe занят); если движок запущен из программы — он остановится вместе с ней.
- **Linux:** `./build-linux.sh` (Rust `~/.cargo/bin`, Node LTS `~/.local/node-v26.13.1-linux-x64` — скрипт находит сам).
  Пакеты: `libwebkit2gtk-4.1-dev build-essential curl wget file libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev`.
- Проверки без сборки: `npx tsc --noEmit -p .` (интерфейс), `check-rust.cmd` / `cargo check` (Rust).

## 4. Релиз (не делался — шаги)

1. Версия: `src-tauri/tauri.conf.json` и `package.json` (сейчас `0.1.0`) — выставить как у движка или своей схемой.
2. `npm run tauri build` (без `--debug`): Windows → `src-tauri/target/release/bundle/{nsis,msi}`;
   Linux → `.../bundle/{deb,appimage,rpm}` (`"targets": "all"`). Release-профиль: LTO, strip, `panic=abort`.
3. Windows: WebView2 есть в Win 10/11; подписи кода нет (SmartScreen предупредит). Linux: AppImage тянет WebKitGTK.
4. Иконки — `src-tauri/icons/` (сейчас стандартные от шаблона, кроме логотипа в интерфейсе) — заменить на свои.
5. CI: удобнее всего `tauri-apps/tauri-action` в `.github/workflows` (сборка Windows + Linux на тег).
   В репозитории уже есть `cpu-contract.yml` — новый workflow отдельно.
6. Программа ищет движок: поле «Папка движка» на вкладке «Сервер» → `QUINTESSENTIA_ROOT` → папки выше exe →
   `~/quintessentia` (Linux). На Windows движок запускается в WSL (`wsl.exe --exec bash -c …`, папка `~/quintessentia`).

## 5. Что программа берёт у движка (не переименовывать без предупреждения)

- `GET /api/info`: `engine.*` (модель, `vram_plan`, `allocated_vram_mib`, `ram_pool`, `expert_cache`, `last_metrics`),
  `limits.*` (`effective_context_length`, `max_input_tokens`, `max_output_tokens`, `calibrated`, …), `gpu`, `calibration`,
  `lan_ip`, `lan_web_url`, `version`.
- `POST /v1/chat/completions` (stream): чанки `quintessentia_live {tokens, phase}`, итоговые метрики
  (`decode_tok_per_s`, `generated_tokens`, `prompt_tokens`, `prefill_ms`, `cached_prefix_tokens`, `peak_vram_mib`).
- Desktop запрашивает сжатие через `POST /v1/chat/completions` с `quintessentia_purpose="compaction"`
  и `use_session_cache=false`. Завершённая сводка хранится в чате клиента. Следующий обычный запрос
  включает `[Context Summary]\n…` и `Understood. Continuing from the compacted context.`.
  Отдельный вызов `POST /api/compact` сохраняет новую эпоху на сервере. Desktop его не вызывает.
- CLI: `models --json`, `doctor` (текстовые строки `  Ключ : значение`; JSON в `/dev/stdout` через пайп WSL не пишется),
  `download <ref> --lang --file --no-verify`, `serve --help` (по нему программа узнаёт `--advertise-host`).
- **Файл маяка** `~/.quintessentia/live_telemetry.json` (из WSL — в профиль Windows): поля `pid, active, phase, turn, model,
  tokens, tok_s, avg_tok_s, peak_tok_s, prompt_tokens, cached_prefix_tokens, prefill_done, prefill_total, prefill_tok_s, ttft_ms`.
  По нему программа показывает статистику запросов с любых устройств. Проверено на Qwythos: совпадает с логом движка.

## 6. Предложения по движку (по желанию)

1. **Файл маяка общий для всех движков** — два движка перетирают друг друга. Лучше `live_telemetry_<port>.json`
   (или поле `port` в снимке) — программа сможет выбрать свой.
2. В файл пишется `answer_preview`/`thinking_preview` — чужие ответы лежат на диске открытым текстом.
   Программа их отбрасывает; HUD они, видимо, нужны — может, флагом выключать.
3. Для движка на **другом** компьютере файла нет — в `/api/info` пригодились бы живые счётчики текущего запроса
   (`generation.tokens`, `tok_s`, `phase`, `started_at`, `client`). Тогда статистика внешних запросов будет и по сети.
4. Прогрев при загрузке пишет в маяк ходы (`turn` 1–2) — программа их отсеивает по «HTTP ещё не отвечает»;
   явный признак `warmup: true` был бы надёжнее.
5. Не выяснено: сервер в 03:56:55 остановился штатным сигналом — не от программы и не от Claude.

## 7. Не проверено вживую

Скачивание с HF с настоящим прогрессом; баннер «перезапустить с другой моделью»; экспорт `.md` и горячие клавиши
в окне; запуск движка из Linux-версии; установщики (`tauri build` без `--debug`); ForgeMind 404 (ждали, нет ли `#`
в конце адреса провайдера — режим «точный URL», `LlmModels.kt:678`).

## 8. Что дальше по функциям

Список по важности — `FEATURES_FROM_FORGEMIND_RU.md`, раздел «Не сделано». Главное: агентный слой
(ACI + панель руководителя с подтверждениями), затем MCP/навыки/плагины, зрение и генерация изображений.
