# ML Project — Прогнозирование цены книг

**Студент:**  Левцов Никита

**Группа:** БИВ 237


## Оглавление

1. Описание задачи
2. Структура репозитория
3. Запуск проекта
4. Данные
5. Результаты
6. Отчёт

### Задача

Тип задачи: **регрессия**

Цель проекта — построить модель машинного обучения для прогнозирования цены книги на основе её метаданных.

В качестве признаков используются:

- автор
- издательство
- язык
- формат книги
- количество страниц
- рейтинг
- количество оценок
- описание книги
- жанры
- другие метаданные

Основная задача — минимизировать ошибку предсказания стоимости книги для использования в системах ценообразования онлайн-книжных магазинов.
```
### Датасет

Источник данных:

Online Bookstore Dataset  
Kaggle: https://www.kaggle.com/datasets/welsneil/online-bookstore-dataset

Размер датасета:

- исходно: 52 478 строк, 21 признак
- после очистки: 44 774 строк
- после feature engineering: 26 признаков

Целевая переменная:

price

Целевая метрика

Основная метрика качества:

MAE (Mean Absolute Error)

Почему выбрана именно она:

MAE показывает среднюю абсолютную ошибку предсказания цены в понятных единицах измерения и хорошо подходит для задач регрессии, где важно минимизировать фактическую ошибку прогноза.

Дополнительно используются:

RMSE
R²

Но приоритет отдаётся именно MAE.

Структура репозитория

.
├── data
│   ├── raw                 # исходные данные
│   │   └── books.csv
│   └── processed           # очищенные данные
│       ├── clean_books.csv
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
│
├── models
│   ├── train_baseline.py   # baseline модели
│   ├── train_catboost.py   # финальная модель CatBoost
│   └── results_baseline.csv
│
├── notebooks
│   └── cp1_eda.ipynb       # EDA и визуализации
│
├── presentation            # презентация защиты
│
├── report                  # финальный отчёт
│
├── src
│   ├── __init__.py
│   └── data_preprocessing.py
│
├── tests
│
├── requirements.txt
└── README.md

Запуск проекта
1. Клонирование репозитория

git clone <repo_url>
cd hseml-group-project-nld5

2. Создание виртуального окружения

python -m venv .venv

Активация:

Windows:

source .venv/Scripts/activate

Linux / macOS:

source .venv/bin/activate

3. Установка зависимостей

pip install -r requirements.txt

4. Предобработка данных

python src/data_preprocessing.py

Будут созданы:

clean_books.csv
train.csv
val.csv
test.csv

5. Обучение baseline-моделей

python models/train_baseline.py

Модели:

Linear Regression
Ridge Regression
Random Forest

6. Обучение финальной модели

python models/train_catboost.py

Финальная модель:

CatBoostRegressor

Данные
Очистка данных включала:
удаление пропусков
обработку категориальных признаков
удаление выбросов (IQR)
приведение типов данных
feature engineering

Новые признаки:

title_length
description_length
author_count
genres_count
log_numRatings

Результаты:

| Модель            |       MAE |  RMSE |    R² |
| ----------------- | --------: | ----: | ----: |
| Linear Regression |     1.276 | 1.804 | 0.055 |
| Ridge Regression  |     1.246 | 1.766 | 0.094 |
| Random Forest     |     1.242 | 1.792 | 0.067 |
| CatBoost          | **1.147** | 1.768 | 0.092 |

Лучшая модель

Финальной моделью выбрана CatBoost, так как она показала лучший результат по основной метрике MAE.

Отчёт

Финальный отчёт проекта находится в папке:

report/

Notebook с EDA:

notebooks/cp1_eda.ipynb