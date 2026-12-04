# MLOps Airbnb Project

## Описание
Учебный проект по MLOps (ДЗ1): предсказание цен на жилье (Airbnb). 
Включает чтение данных из S3, обучение модели, упаковку в sklearn Pipeline и развертывание через Docker (Batch и API).

## Структура проекта
- `01_read_data.ipynb` — ноутбук для чтения данных из S3 с механизмом fallback.
- `02_pipeline.ipynb` — ноутбук для обучения модели и сохранения Pipeline.
- `src/` — Python-скрипты для обучения и API.
- `Dockerfile` — конфигурация Docker.
- `.gitignore` — исключения для Git (включая секреты и данные).
- `README.md` — описание проекта.

## Среда выполнения и установка
Ноутбуки разрабатывались и запускались в среде **Google Colab**

Для установки необходимых библиотек выполянется команда:
```
!pip install boto3
```

## Источник данных и настройка S3
Исходные данные хранятся в S3-совместимом хранилище (Yandex Cloud Object Storage).

- **S3 Endpoint:** `https://storage.yandexcloud.net`
- **S3 Bucket:** `mlops26-course-bucket`
- **S3 Key:** `prepared/train.csv`
- **Локальная копия:** `data/train.csv`

Для доступа к S3 используются ключи `KEY_ID` и `ACCESS_KEY`. Они импортируются из файла `secretkeys.py`, который добавлен в `.gitignore` и не публикуется в репозиторий.
