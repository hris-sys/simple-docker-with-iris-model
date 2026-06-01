# Iris ML Prediction API (Docker)

Система за машинно обучение, която зарежда обучен `RandomForestClassifier`
(scikit-learn) върху набора Iris и предоставя REST API чрез FastAPI,
опакован в Docker.

## Архитектура

```
.
├── Dockerfile
├── requirements.txt
├── train_model.py        # Обучава модела и го записва в models/iris_model.joblib
├── app/
│   ├── main.py           # FastAPI приложение и handlers за грешки
│   ├── model.py          # Зареждане на модела + prediction wrapper
│   └── schemas.py        # Pydantic схеми за валидация
├── models/               # Записани .joblib артефакти
└── tests/                # pytest тестове
```

## REST крайни точки

| Метод | Път              | Описание                                            |
| ----- | ---------------- | --------------------------------------------------- |
| GET   | `/`              | Информация за API-то                                |
| GET   | `/health`        | Health check, връща дали моделът е зареден          |
| GET   | `/model/info`    | Метаданни за модела (вид, features, класове)        |
| POST  | `/predict`       | Прогноза за един образец                            |
| POST  | `/predict/batch` | Прогнози за списък от образци (1–1000)              |
| GET   | `/docs`          | Auto-generated Swagger UI                           |

### Пример заявка

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

Отговор:

```json
{
  "predicted_class": "setosa",
  "predicted_class_index": 0,
  "probabilities": {"setosa": 0.99, "versicolor": 0.01, "virginica": 0.0}
}
```

## Обработка на грешки

- **422 Unprocessable Entity** — невалидна заявка (липсващи полета,
  грешен тип, отрицателни/прекалено големи стойности, неочаквани полета).
  Pydantic схемите забраняват `extra` полета и валидират диапазона.
- **400 Bad Request** — модел грешка по време на прогнозиране
  (несъвместима форма на входа).
- **503 Service Unavailable** — моделът не е зареден (например файлът липсва).
- Всеки error response има формат `{"error": "...", "detail": "..."}`.

## Локално стартиране (без Docker)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
uvicorn app.main:app --reload
```

API ще е достъпен на `http://localhost:8000`.
Swagger UI: `http://localhost:8000/docs`.

## Стартиране с Docker

### 1. Build на image

```bash
docker build -t iris-ml-api .
```

По време на build-а:

1. Инсталират се системни build dependencies.
2. Инсталират се Python зависимостите от `requirements.txt`.
3. Стартира се `train_model.py`, който обучава модела и го записва
   в `/app/models/iris_model.joblib` вътре в image-а.

### 2. Run на контейнер

```bash
docker run --rm -p 8000:8000 --name iris-api iris-ml-api
```

### 3. Проверка

```bash
curl http://localhost:8000/health
curl http://localhost:8000/model/info
```

### 4. Спиране

```bash
docker stop iris-api
```

## Тестове (pytest)

Локално:

```bash
pip install -r requirements.txt
pytest -v
```

В контейнер (без преизграждане на image-а):

```bash
docker run --rm -v "$(pwd):/app" -w /app iris-ml-api pytest -v
```

Тестовете покриват: успешни прогнози, batch прогнози, липсващи полета,
грешни типове, отрицателни стойности, неочаквани полета, празни batch-ове.

## Конфигурация

| Променлива на средата | По подразбиране            | Описание                                |
| --------------------- | -------------------------- | --------------------------------------- |
| `MODEL_PATH`          | `models/iris_model.joblib` | Път до сериализирания модел вътре в контейнера |
