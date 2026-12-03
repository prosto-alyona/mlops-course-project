# mlops-course-project
В процессе доработки

MLOps course project: S3, Docker,  MLflow, CI

# MLOps Course Project: ML Pipeline & Docker

## 📌 Описание задачи
В рамках проекта реализуется полный цикл MLOps: от чтения данных из S3 и обучения модели до упаковки в Docker-контейнеры и развертывания API.
**Задача:** [Регрессия] (задача).
**Модель:** [LogisticRegression].

## 📊 Данные
Исходные данные хранятся в S3-совместимом хранилище (например, Yandex Object Storage, MinIO или AWS S3).
- **Путь:** `s3://<bucket_name>/<path_to_file>.csv`
- **Целевой признак:** `<target_column>`
- **Признаки:** [колонки — числовые, категориальные и т.д.]

## 📂 Структура проекта
```text
.
├── .github/workflows/    # CI/CD пайплайны (GitHub Actions)
├── notebooks/            # Jupyter ноутбуки для исследования
│   ├── 01_training.ipynb
│   ├── 02_pipeline.ipynb
│   └── 03_mlflow.ipynb
├── src/                  # Исходный код
│   ├── train.py          # Скрипт обучения модели
│   └── api.py            # FastAPI приложение
├── tests/                # Pytest тесты
├── app.py                # Streamlit приложение
├── Dockerfile.train      # Dockerfile для обучения
├── Dockerfile.api        # Dockerfile для API
├── compose.yaml          # Docker Compose конфигурация
├── requirements.txt      # Зависимости Python
└── README.md
