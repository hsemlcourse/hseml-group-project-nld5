# Book Price Prediction API

FastAPI-сервис для предсказания цены книги по её метаданным.

## Запуск

```bash
uvicorn app.main:app --reload
После запуска Swagger UI доступен по адресу:
http://127.0.0.1:8000/docs
[200~Endpoint
GET /

Проверка работы API.

POST /predict

Возвращает предсказанную цену книги.

Пример запроса:
{
  "rating": 4.2,
  "pages": 320,
  "numRatings": 1500,
  "likedPercent": 92,
  "title_length": 25,
  "description_length": 800,
  "author_count": 1,
  "genres_count": 3,
  "language": "English",
  "bookFormat": "Paperback",
  "publisher": "Penguin Books"
}
Пример ответа:
{
  "predicted_price": 4.21
}
