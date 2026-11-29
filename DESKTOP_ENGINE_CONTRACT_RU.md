# Контракт движка для Quintessentia Desktop — 29.11.2026

Desktop — основной клиент по решению Антона. Папка desktop/ остаётся у Claude.

Реализованы пункты 1–6:

1. /api/info и авторизованный /health: верхнее gpu. Общий gpu_probe.py читает NVML без subprocess и импорта HUD, лениво, с общим кэшем 0.5 с и блокировкой. Windows DLL, Linux/WSL SO; без NVIDIA — {}. Все 12 согласованных полей сохранены, дополнительные поля HUD тоже.
2. HUD берёт api_key из конфига и передаёт Bearer. Отдельно устанавливаемый HUD получает gpu_probe.py в bundle.
3. serve --advertise-host <IPv4> или QUINTESSENTIA_ADVERTISE_HOST задаёт адрес паспорта, URL и payload маяка. Явный аргумент сильнее ENV. Bind-адрес не меняется. NAT/portproxy и доставка UDP через WSL этим не настраиваются.
4. Каждый SSE data-чанк: quintessentia_live = {tokens, phase}. tokens — накопленное число реально принятых token IDs, включая reasoning и служебные токены по тем же правилам, что итоговый usage. Пустые progress-чанки передают счётчик при буферизации текста/маркеров. Повтор счётчика не означает новые токены. Последнее значение равно usage.completion_tokens.
5. /api/info: верхнее calibration из engine.calibration, или null.
6. Harmony делится в общем движке: analysis → thinking/reasoning_content, final → answer/content. Начальная фаза берётся из хвоста prompt. Разметка может пересекать любые границы чанков; маркеры и заголовки не попадают в answer_text. Общее разделение действует для JSON и SSE.

Проверки: Linux 32/32. Windows 31/32, включая 8/8 новых тестов; старый тест CLI падает на отсутствующем transformers.integrations.gguf, что воспроизведено на коде до правок. Среда пакетов не обновлялась. Windows CUDA-инференция не проверена.

Живой Linux HTTP/SSE: Qwythos — 193 токена в 103 текстовых чанках, счётчик совпал с usage; GPT-OSS — 46 токенов в 36 чанках, reasoning отдельно, финальный ответ 4. Проверены auth, HUD Bearer, NVML и опубликованный адрес; калибровка измерена на Qwythos. Первые API-проверки выполнены с пулом off. Дополнительный полный Qwythos HTTP/SSE-прогон прошёл с реальным закреплённым общим пулом 2 GiB: 1939 выделений, 1830 повторных использований, после закрытия physically_locked_bytes=0 и backing_released=true. Производственный режим auto не менялся. Отдельные quality-прогоны k=5/k=8 использовали настоящий auto-пул около 7.2 GiB, оба освобождены.

Ранний опыт после ошибки выделения CUDA памяти прервался при наблюдаемом перезапуске WSL; причина перезапуска не установлена. Прерванный опыт и ошибка inference_mode в тестовой обвязке сохранены отдельно и не засчитаны успешными. Производственная настройка RAM auto не менялась.

Все 7 файлов кода/тестов синхронизированы в D:, Windows C: и Linux с проверкой SHA256. Только собственные изменения входят в ENGINE_CHANGES.diff; desktop/ не менялся этим проходом. Коммита и релиза в этом проходе нет.

Владелец Desktop: движок теперь объявляет --advertise-host в serve --help. В прочитанной D:-копии buildArgv/engine.rs автоматическое добавление этого флага не найдено; desktop/ не правился. gpu и quintessentia_live клиент уже читает. GUI, инсталлятор и Linux-сборка Desktop здесь не проверялись.

На следующий релиз: /api/models/local, download+progress, prepare, doctor. Предложения о KV после compact/мгновенной отмене из памятки Desktop не реализовывались этим проходом.

Детали: UNIT_TEST_RESULTS.json, LIVE_QWYTHOS.json, LIVE_GPTOSS.json, SYNC_HASHES.json, MEMORY_RECOVERY_OBSERVATION.json в этой папке.
Сравнение с BF16: D:\Quintessentia Storage\quality_reference_20261129_codex\RESULTS_RU.md.

Канонические артефакты: D:\Quintessentia Storage\desktop_engine_contract_20261129_codex
