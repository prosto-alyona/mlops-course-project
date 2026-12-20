# MLOps Airbnb Project

## Описание задачи
Учебный проект по MLOps (**ДЗ1: ML-пайплайн и Docker**): решение задачи регрессии для предсказания цен на жилье (Airbnb, данные по Лондону).
В рамках первой части проекта реализован полный цикл работы с моделью: загрузка данных из S3, обучение и сохранение воспроизводимого `sklearn` Pipeline, а также контейнеризация обучения (Batch) и инференса (FastAPI) с объединением через Docker Compose и общий Docker volume.

## Структура проекта
- `01_read_data.ipynb` — проверка подключения и чтения данных из S3-хранилища (с fallback-механизмом).
- `01_training.ipynb` — разведочный анализ, разделение выборки на `train`/`test`, предобработка признаков, обучение модели и расчёт метрик.
- `02_pipeline.ipynb` — объединение предобработки (`ColumnTransformer`) и модели в единый `sklearn.pipeline.Pipeline`, сериализация в `model.pkl` и проверка воспроизводимости предсказаний.
- `model.rar` — архив с сериализованным файлом обученного пайплайна (`model.pkl`) из этапа 3.
- `src/` — исходный код сервисов:
  - `train.py` — скрипт для чтения данных из S3, обучения `Pipeline` и сохранения `model.pkl` в общий volume;
  - `api.py` — FastAPI-приложение, загружающее готовый `model.pkl` при старте и обрабатывающее запросы на предсказание (`POST /predict`).
- `Dockerfile.train` — Dockerfile для сборки контейнера обучения модели (Batch).
- `Dockerfile.api` — Dockerfile для сборки контейнера с REST API (FastAPI).
- `compose.yaml` — оркестрация сервисов `train` и `api` с общим volume для передачи артефакта `model.pkl`.
- `requirements.txt` — список Python-зависимостей проекта.
- `.gitignore` — правила исключения временных файлов, окружений, локальных данных, артефактов модели и секретов из Git.
- `README.md` — документация проекта и инструкции по запуску.

## Источник данных и настройка S3
Исходные данные хранятся в S3-совместимом хранилище **Yandex Cloud Object Storage**:

- **S3 Endpoint:** `https://yandexcloud.net`
- **S3 Bucket:** `mlops26-course-bucket`
- **S3 Key:** `prepared/train.csv`
- **Локальная копия (fallback):** `data/train.csv`

### Переменные окружения
В соответствии с требованиями безопасности S3-ключи не хранятся в коде, Docker-образах или `compose.yaml`, а передаются извне через переменные окружения:

- `KEY_ID` — идентификатор статического ключа доступа (Access Key ID);
- `ACCESS_KEY` — секретный ключ доступа (Secret Access Key).

Перед запуском задайте переменные окружения в терминале или создайте локальный файл `.env` в корне проекта (он добавлен в `.gitignore` и не публикуется в Git):

```bash
KEY_ID=ваш_идентификатор_ключа
ACCESS_KEY=ваш_секретный_ключ
```

## Запуск проекта через Docker Compose (основной способ)

1. Убедитесь, что переменные окружения `KEY_ID` и `ACCESS_KEY` заданы (в системе или в локальном `.env` файле).
2. Соберите образы и запустите сервисы командой:

```bash
docker compose up --build
```

### Как это работает:
- Сначала запускается сервис **`train`**: он скачивает данные из S3, обучает `sklearn` Pipeline, выводит метрики (`MAE`, `R2`), сохраняет артефакт `model.pkl` в общий Docker volume (`model_volume`) и завершается с кодом `0`.
- После успешного завершения `train` (`condition: service_completed_successfully`) автоматически стартует сервис **`api`**: он загружает готовый `model.pkl` из общего volume без повторного обучения и поднимает REST API на порту `8000`.

## Пример запроса к API (`POST /predict`)

После запуска контейнеров можно отправить тестовый HTTP-запрос для получения предсказания цены.

### Через `curl` (Linux/macOS):
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
           "latitude": 51.43411,
           "longitude": -0.16102,
           "accommodates": 2,
           "bathrooms": 1.0,
           "bedrooms": 1.0,
           "beds": 1.0,
           "minimum_nights": 1.0,
           "neighbourhood_cleansed": "Wandsworth",
           "property_type": "Entire serviced apartment",
           "room_type": "Entire home/apt"
         }'
```

### Через PowerShell (Windows):
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -ContentType "application/json" -Body '{"latitude": 51.43411, "longitude": -0.16102, "accommodates": 2, "bathrooms": 1.0, "bedrooms": 1.0, "beds": 1.0, "minimum_nights": 1.0, "neighbourhood_cleansed": "Wandsworth", "property_type": "Entire serviced apartment", "room_type": "Entire home/apt"}'
```

### Пример ответа:
```json
{
  "predicted_price": 135.31
}
```

## Локальный запуск ноутбуков (без Docker)
Ноутбуки тестировались на **Python 3.12**. Для локального запуска установите зависимости:

```bash
python -m pip install -r requirements.txt
```
1. Задайте переменные окружения KEY_ID и ACCESS_KEY (или добавьте их в раздел «Секреты» в Google Colab).
2. Последовательно выполните ячейки в ноутбуке 01_training.ipynb для проверки чтения данных из S3 и базового обучения.
3. Выполните ноутбук 02_pipeline.ipynb для обучения финального Pipeline, сохранения его в model.pkl и проверки инференса без повторного обучения.

## Домашнее задание 2: Расширение MLOps-пайплайна

### 1. Трекинг экспериментов в MLflow (`03_mlflow.ipynb`)
- Переиспользует модульные функции обучения из `src/train.py`.
- Логирует гиперпараметры, метрики качества (`MAE`, `R2`) и обученные артефакты `sklearn.pipeline.Pipeline` для нескольких запусков.
- Выводит сводную таблицу сравнения запусков с помощью `mlflow.search_runs()`.

### 2. Автоматическое тестирование (`tests/`)
- Юнит-тесты для предобработки данных и обучения пайплайна (`tests/test_train.py`).
- Тесты API-эндпоинтов `/health` и `/predict` с использованием FastAPI `TestClient` (`tests/test_api.py`).
- Локальный запуск:
  ```bash
  python -m pytest -v
  ```

### 3. Continuous Integration (`.github/workflows/ci.yml`)
- Автоматически устанавливает зависимости и запускает `python -m pytest -v` при каждом `push` и `pull_request` в ветку `main`.

### 4. Интерфейс анализа предсказаний на Streamlit (`app.py`)
- Интерактивный дашборд для сравнения базовой и новой выборок предсказаний из CSV (сводные статистики, наложенная гистограмма распределений, boxplot и сравнение по типу жилья `room_type`).
- Локальный запуск:
  ```bash
  streamlit run app.py
  ```
