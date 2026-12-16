# ЛР6. Случайный лес (Healthy Meal Plan, цель is_healthy)

Классификация блюд: здоровое или нет. Случайный лес `RandomForestClassifier` из sklearn:
базовая модель с параметрами по умолчанию, подбор гиперпараметров через `GridSearchCV` (по F1 класса «здоровое»),
затем важность признаков по Джини и перестановочная важность на test.
Метрики: accuracy, precision, recall, F1 и матрица ошибок; для сравнения — константа «всегда нездоровое».

Запуск (из папки lab6):

    pip install numpy pandas matplotlib seaborn scikit-learn

Откройте `lab6.ipynb` (Jupyter / VS Code) и нажмите Run All.
Файл `healthy_meal_plans.csv` (те же 500 блюд, что в ЛР5) лежит рядом с ноутбуком.
Задание: `task.docx`.

Результат (test): базовый лес — accuracy 0,94, precision 1,00, recall 0,33, F1 0,50;
после GridSearchCV (`class_weight='balanced'`, `n_estimators=100`, `max_depth=None`, `min_samples_leaf=1`) —
accuracy 0,98, precision 0,89, recall 0,89, F1 0,89.
Больше всего на решение влияют калории, жиры, белки, углеводы и число ингредиентов, флаги диеты почти не нужны.
В ноутбуке 5 графиков (в том числе 2 матрицы ошибок и 2 графика важности признаков).
