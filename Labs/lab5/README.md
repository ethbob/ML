# ЛР5. Дерево решений «с нуля»

Своя реализация дерева решений для классификации (критерий Джини, прирост информации,
4 критерия останова, метрика accuracy) и сравнение с `sklearn.tree.DecisionTreeClassifier`.

Запуск (из папки lab5):

    pip install -r requirements.txt
    python lab5_decision_tree.py

Или откройте `lab5_decision_tree.ipynb` (Jupyter / VS Code) и нажмите Run All.
Файл `healthy_meal_plans.csv` (второй датасет, из ЛР4) лежит рядом со скриптом.

Результат: структура дерева, предсказания и accuracy совпадают с sklearn (см. вывод программы), 3 графика в `figures/`.
Подробный разбор: `ЛР5_объяснение.pdf`.
