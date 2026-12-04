# MLOps Airbnb Project

## Описание
Учебный проект по MLOps: предсказание цен на жилье (Airbnb)
Включает чтение данных из S3, обучение модели и упаковку в Docker.

## Структура
- `01_read_data.ipynb` — чтение данных из S3 с fallback.
- `02_pipeline.ipynb` — обучение модели.
- `src/` — Python-скрипты.
- `Dockerfile` — конфигурация Docker.

## Настройка S3
Для доступа к S3 используется файл `secretkeys.py`