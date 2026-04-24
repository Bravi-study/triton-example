# FastAPI + Triton Demo

Этот проект показывает типичную связку:

- FastAPI принимает HTTP-запросы, валидирует JSON и вызывает Triton.
- Triton выполняет inference и сам решает, как динамически батчить несколько запросов.
- Python backend модель живёт в `models/vector_transform/1/model.py` и управляется через `models/vector_transform/config.pbtxt`.

## Что здесь демонстрируется

1. Как связать FastAPI с Triton без смешивания обязанностей.
2. Как `config.pbtxt` управляет Python backend моделью.
3. Как работает dynamic batching в Triton и почему он должен жить на стороне Triton, а не FastAPI.

## Структура проекта

```text
.
├── Dockerfile
├── README.md
├── docker-compose.yml
├── load_test.py
├── main.py
├── models/
│   └── vector_transform/
│       ├── 1/
│       │   └── model.py
│       └── config.pbtxt
├── pyproject.toml
├── schemas.py
├── test_api.py
└── triton_service.py
```

## Поток запроса

```text
Client -> FastAPI /predict -> Triton HTTP API -> Triton scheduler
      -> dynamic batching -> model.py execute(requests) -> FastAPI response
```

Ключевой момент: FastAPI отправляет один логический inference request на каждый HTTP-запрос. Если несколько запросов приходят почти одновременно, Triton может объединить их в один batched запуск. Для Python backend это видно по `len(requests)` внутри `execute`.

## Кто за что отвечает

### На стороне FastAPI

- HTTP-контракт и JSON-схемы.
- Валидация входных данных.
- Преобразование JSON в Triton tensor input.
- Перевод ошибок Triton в HTTP-ответы.
- Техническая интеграция с Triton client.

### На стороне Triton

- Model repository и загрузка `model.py`.
- Конфигурация `config.pbtxt`.
- Dynamic batching: `max_batch_size`, очередь, задержка, scheduler.
- Выполнение model logic в `execute`.
- Model readiness и inference runtime.

## Почему batching должен жить в Triton

Потому что batching относится не к HTTP API, а к inference scheduler'у.

- Triton видит очередь inference requests.
- Triton знает `max_batch_size`, доступные model instances и queue delay.
- Triton может балансировать throughput и latency ближе к месту выполнения модели.
- FastAPI не должен копировать планировщик inference, иначе API-слой начнёт смешиваться с compute-layer.

Если батчить в FastAPI вручную, вы теряете простоту API, дублируете возможности Triton и получаете менее предсказуемую настройку latency/throughput.

## Что важно в `config.pbtxt`

```text
backend: "python"
max_batch_size: 8
dynamic_batching {
  max_queue_delay_microseconds: 10000
}
```

- `backend: "python"` говорит Triton, что модель надо загружать через Python backend.
- `model.py` обязан лежать в `models/<model_name>/1/model.py`.
- `max_batch_size: 8` разрешает Triton формировать batch до восьми запросов.
- `dynamic_batching` включает серверный batching. В этом демо Triton ждёт до 10 мс, чтобы успеть объединить близко пришедшие запросы.
- `parameters.scale_factor` читается в `initialize` и влияет на вычисление в `model.py`.

## Как устроена модель

Модель принимает input `values` и возвращает:

- `scaled_values`: входной вектор, умноженный на `scale_factor`.
- `sum`: сумму масштабированного вектора.

В `model.py` важна именно эта строка смысла:

- `execute(self, requests)` получает список запросов, который Triton уже сгруппировал scheduler'ом.

То есть batching в этом примере виден так:

- один HTTP-запрос FastAPI -> один Triton inference request;
- несколько близких HTTP-запросов -> один вызов `execute` с `request_count > 1`.

## Запуск через Docker Compose

```bash
docker compose up --build
```

После старта будут доступны:

- FastAPI: `http://localhost:8008`
- FastAPI docs: `http://localhost:8008/docs`
- Triton HTTP: `http://localhost:8000`

Если у вас в окружении требуется логин в NGC для `nvcr.io`, выполните его заранее.

## Локальный запуск без Compose

Сначала поднимите Triton в контейнере:

```bash
docker run --rm \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  --shm-size=1g \
  -v $(pwd)/models:/models \
  nvcr.io/nvidia/tritonserver:24.12-py3 \
  tritonserver --model-repository=/models --log-verbose=1
```

Потом запустите FastAPI локально:

```bash
uv sync
TRITON_URL=localhost:8000 uv run uvicorn main:app --reload --port 8008
```

## Пример запроса

```bash
curl -X POST http://localhost:8008/predict \
  -H 'Content-Type: application/json' \
  -d '{"values": [1, 2, 3, 4]}'
```

Пример ответа:

```json
{
  "model_name": "vector_transform",
  "input_values": [1.0, 2.0, 3.0, 4.0],
  "scaled_values": [2.5, 5.0, 7.5, 10.0],
  "scaled_sum": 25.0
}
```

## Как увидеть dynamic batching

1. Поднимите проект через Compose.
2. Отправьте параллельную нагрузку:

```bash
uv run python load_test.py --requests 8 --vector-length 4
```

3. Посмотрите логи Triton.

Ожидаемый признак batching:

```text
vector_transform execute called with request_count=4
```

Если у вас постоянно `request_count=1`, увеличьте количество одновременных запросов в `load_test.py` или подстройте `max_queue_delay_microseconds`.

## Тесты

```bash
uv run pytest
```

Тесты не поднимают Triton. Они подменяют сервис фейком и проверяют API-контракт FastAPI отдельно от inference runtime.
