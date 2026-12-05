# MLOps Airbnb Project

## Описание
Учебный проект по MLOps (ДЗ1): решение задачи регрессии для предсказания цен на жилье (Airbnb)

В рамках первой части проекта реализован полный цикл работы с моделью: загрузка данных из S3, обучение и сохранение воспроизводимого `sklearn` Pipeline, а также контейнеризация обучения (Batch) и инференса (FastAPI) с объединением через Docker Compose и общий Docker volume.

## Структура проекта
- `01_read_data.ipynb` — проверка подключения и чтения данных из S3-хранилища (с fallback-механизмом)
- `01_training.ipynb` — разведочный анализ, разделение выборки на `train`/`test`, предобработка признаков, обучение модели и расчёт метрик
- `02_pipeline.ipynb` — объединение предобработки (`ColumnTransformer`) и модели в единый `sklearn.pipeline.Pipeline`, сериализация в `model.pkl` и проверка воспроизводимости предсказаний
- `model.rar` — хранит model.pkl, файл сохраненной обученной модели
- `src/` — исходный код сервисов:
  - `train.py` — скрипт для чтения данных из S3, обучения `Pipeline` и сохранения `model.pkl` в общий volume;
  - `api.py` — FastAPI-приложение, загружающее готовый `model.pkl` при старте и обрабатывающее запросы на предсказание (`POST /predict`).
- `Dockerfile.train` — Dockerfile для сборки контейнера обучения модели (Batch)
- `Dockerfile.api` — Dockerfile для сборки контейнера с REST API (FastAPI)
- `compose.yaml` — оркестрация сервисов `train` и `api` с общим volume для передачи артефакта `model.pkl`
- `requirements.txt` — список Python-зависимостей проекта
- `.gitignore` — правила исключения временных файлов, окружений, локальных данных, артефактов модели и секретов из Git
- `README.md` — документация проекта и инструкции по запуску.

## Окружение и установка зависимостей
Ноутбуки разрабатывались и тестировались в **Google Colab** на **Python 3.12**.

Для локального запуска установите необходимые библиотеки одной командой:

```bash
python -m pip install boto3 numpy==2.3.5 pandas==2.2.3 scikit-learn==1.6.1
```

## Источник данных и настройка S3
Исходные данные хранятся в S3-совместимом хранилище **Yandex Cloud Object Storage**:

- **S3 Endpoint:** `https://storage.yandexcloud.net`
- **S3 Bucket:** `mlops26-course-bucket`
- **S3 Key:** `prepared/train.csv`
- **Локальная копия:** `data/train.csv`

### Переменные окружения
В соответствии с требованиями безопасности S3-ключи не хранятся в коде, Docker-образах или `compose.yaml`, а передаются извне через переменные окружения:

- `KEY_ID` — идентификатор статического ключа доступа (Access Key ID);
- `ACCESS_KEY` — секретный ключ доступа (Secret Access Key).

Перед запуском задайте переменные окружения в терминале (или создайте локальный `.env` файл, добавленный в `.gitignore`):

```bash
export KEY_ID="ваш_идентификатор_ключа"
export ACCESS_KEY="ваш_секретный_ключ"
```

## Запуск проекта через Docker Compose (основной способ)

1. Убедитесь, что переменные окружения `KEY_ID` и `ACCESS_KEY` заданы в текущей сессии терминала.
2. Соберите образы и запустите сервисы командой:

```bash
docker compose up --build
```

### Как это работает:
- Сначала запускается сервис **`train`**, он скачивает данные из S3, обучает `sklearn` Pipeline, сохраняет артефакт `model.pkl` в общий Docker volume и завершается с кодом `0`.
- После успешного завершения `train` (`condition: service_completed_successfully`) автоматически стартует сервис **`api`**, он загружает готовый `model.pkl` из общего volume без повторного обучения и поднимает сервер на порту `8000`.

## Пример запроса к API (`POST /predict`)

После запуска контейнеров можно отправить тестовый HTTP-запрос для получения предсказания цены.

### Через `curl`:
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
           "neighbourhood_group": "Manhattan",
           "neighbourhood": "Midtown",
           "latitude": 40.75362,
           "longitude": -73.98377,
           "room_type": "Entire home/apt",
           "minimum_nights": 2,
           "number_of_reviews": 45,
           "reviews_per_month": 1.2,
           "calculated_host_listings_count": 1,
           "availability_365": 180
         }'
```

### Пример ответа:
```json
{
  "predicted_price": 195.42
}
```

## Локальный запуск ноутбуков (без Docker)
Ноутбуки тестировались на **Python 3.12**. Для локального запуска установите зависимости:

```bash
python -m pip install -r requirements.txt
```
*(Либо напрямую: `python -m pip install boto3 numpy==2.3.5 pandas==2.2.3 scikit-learn==1.6.1 fastapi uvicorn`)*

1. Задайте переменные окружения `KEY_ID` и `ACCESS_KEY` (или добавьте их в раздел «Секреты» в Google Colab).
2. Последовательно выполните ячейки в ноутбуке `01_training.ipynb` для проверки чтения данных из S3 и базового обучения.
3. Выполните ноутбук `02_pipeline.ipynb` для обучения финального `Pipeline`, сохранения его в `model.pkl` и проверки инференса без повторного обучения.
