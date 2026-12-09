# GPU Dispatcher

Одиночный арбитр VRAM и очереди задач для GPU-бокса с inference-серверами (llama.cpp через
llama-swap, stable-diffusion.cpp, собственные torch-сервисы). Stdlib-only Python, один файл
`gpdisp.py`, без брокеров и зависимостей: sqlite-журнал, приоритетные билеты, EMA-оценки
длительности, advice-фоллбэки и **KV-чекпойнт-прерывание** LLM-генераций.

![UI](assets/ui.png)

## Для чего

На карте 10 ГБ живут несколько warm-серверов (LLM, гейт компрессии промптов, TTS, диффузия).
Проблема: приоритетная короткая задача (сжатие контекста, озвучка, vision-вызов) упирается в
долгую генерацию, занявшую карту. Диспетчер решает это без «убить и потерять работу»:

- **Приоритетные классы**: `compress`=10, `vision`=20, `episodes`=25, `tts`=30, `img_*`=50
  (меньше = тяжелее, перебивает очередь; per-job `prio` переопределяет класс).
- **Правило ожидания**: `eta = очередь на исполнителе + EMA(своя длительность)`; если
  `eta > цены фоллбэка` (облако/CPU), клиенту сразу возвращается fallback, очередь не отравляется.
- **KV-чекпойнт-прерывание** (главная фича): при `POST /gate/acquire` с живой LLM-генерацией
  диспетчер сохраняет KV-кэш активного слота llama.cpp в файл (`POST /slots {id:0,action:"save"}`),
  паузит/выгружает модель (`llama-swap v277 /api/models/pause|unload`), освобождает VRAM, а на
  release — `resume` + `slots restore`. Замеры: save 7.7K токенов (90 МБ) = ~50 мс, restore =
  24 мс, повторный префилл после восстановления ~1 с вместо загрузки модели заново (~30 с).
- **Пауза диффузии по границам шага** (sd.cpp fork с pause-hook: watcher по env
  `SD_PAUSE_FILE`, проверка на каждом `sample_step`) — картинка досчитывается после релиза.
  Нюанс: хук в stable-diffusion.cpp — патч форка, не входит в этот репозиторий.
- **Прозрачный прокси** `POST /proxy/<exec>/<backend-path>?kind=<class>`: клиент ходит как в
  обычный OpenAI-endpoint, диспетчер сам ставит билет, следит за admission control и пишет
  трафик в историю. Так mem0-экстрактор и vision-вызовы получают и билеты, и прерываемость.

## API

| Эндпоинт | Назначение |
|---|---|
| `POST /job {kind,key,est_s,client}` | решить: ждать или фоллбэк; идемпотентность по `key` |
| `POST /job/<id>/start\|done {est_ms}` | честная бухгалтерия + калибровка EMA |
| `POST /job/<id>/cancel`, `.../reprio {prio}` | управление живой очередью |
| `POST /gate/acquire {max_wait}` | преэмтив под приоритетную работу (KV-save + пауза/выгрузка) |
| `POST /gate/release` | снять паузу, `slots restore`, прогреть резидента обратно |
| `POST /proxy/<exec>/<path>?kind=` | forward + авто-билет + admission control |
| `GET /status` | qstat-style: VRAM, резиденты, очереди по классам, EMA, DLQ |
| `GET /metrics`, `GET /history?n=` | Prometheus + журнал заданий |
| `GET /ui/`, `GET /ui/status` | веб-монитор (тёмная панель: карты, пулы, live-лог, история) |

## Мониторинг

`/ui/` — одностраничный дашборд: состояние карт (VRAM/util/текущая задача), пулы моделей
(warm/sleep/resident), живые задачи с приоритетами, лог обращений, последние задания.
Данные — `GET /ui/status` (JSON), опрос 2.5 с. Отдельного websocket нет.

## Деплой

```
sudo cp gpdisp.py ui.html /opt/gpu-dispatcher/
sudo cp examples/gpu-dispatcher.service /etc/systemd/system/
sudo systemctl enable --now gpu-dispatcher
```

Константы окружения (пути, порты swap/gate/tts, пороги VRAM) — блок `CONSTANTS` в начале
`gpdisp.py`. Диспетчеру нужен NOPASSWD sudo только для `systemctl restart llama-swap`
(освобождение VRAM, когда свап отказывается выгружать резидента).

Профили llama-моделей в llama-swap обязаны иметь `--slot-save-path <dir>` — иначе KV-чекпойнты
не работают. Пример в `examples/llama-swap-profiles.yaml`.

## Примеры клиентов

`scripts/e2e_kv.sh` — acquire при живой генерации → компрессия → release → восстановление KV;
`scripts/e2e_kill.sh` — то же с убийством генерации посредине (префикс восстанавливается);
`scripts/kv_test.sh` — базовый тест `slots save/restore` на голом llama-server.

## Дизайн-решения

- sqlite-журнал вместо брокера (durability без round-trip; переживание рестартов юнита);
- идемпотентность по ключу (workflow_id-стиль), DLQ для упавших прокси-задач;
- полосы весов с зазорами — новые классы вставляются между существующими;
- warm-резиденты = «воркеры»: модели нельзя перенести в воркеры Celery, поэтому очередью
  управляют у исполнителя, а не наоборот.

MIT © dreamer7
