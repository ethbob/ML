# -*- coding: utf-8 -*-
"""
ЛР5. Дерево решений «с нуля» (классификация, критерий Джини).

Что сделано (по заданию):
  1. gini(labels)                  - критерий Джини (неоднородность узла)
  2. gain(left, right, root_gini)  - прирост информации (на сколько разбиение уменьшило Джини)
  3. критерии останова (их 4):     max_depth, min_samples_leaf, min_samples_split, min_gain (+ узел чистый)
  4. accuracy_metric(actual, pred) - доля правильных ответов
  5. сравнение с sklearn.tree.DecisionTreeClassifier: структура дерева, пороги, предсказания и точность должны совпасть.
Запуск:  python lab5_decision_tree.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
SEED = 15
DATA_SEED = 11   # зерно генерации данных (выбрано так, чтобы не было «ничьих» между признаками, см. README)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


# ====================================================================== узлы дерева (из задания)
class Node:
    def __init__(self, index, t, true_branch, false_branch):
        self.index = index              # индекс признака, по которому сравниваем с порогом
        self.t = t                      # порог
        self.true_branch = true_branch  # поддерево, где признак <= порога
        self.false_branch = false_branch  # поддерево, где признак > порога


class Leaf:
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels
        self.prediction = self.predict()

    def predict(self):
        # словарь "класс: количество объектов в листе"
        classes = {}
        for label in self.labels:
            if label not in classes:
                classes[label] = 0
            classes[label] += 1
        # самый частый класс; при равенстве берём МЕНЬШИЙ номер класса (так же делает sklearn)
        return max(sorted(classes), key=classes.get)


# ====================================================================== 1) критерий Джини
def gini(labels):
    """Gini = 1 - сумма p_k^2, p_k - доля класса k в узле. 0 = узел чистый, 0.5 = два класса поровну."""
    n = len(labels)
    if n == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    p = counts / n
    return 1.0 - np.sum(p ** 2)


# ====================================================================== 2) прирост информации
def gain(left_labels, right_labels, root_gini):
    """Прирост = Gini родителя - взвешенная сумма Gini потомков (веса - доли объектов, ушедших влево и вправо)."""
    n_left, n_right = len(left_labels), len(right_labels)
    n = n_left + n_right
    weighted = n_left / n * gini(left_labels) + n_right / n * gini(right_labels)
    return root_gini - weighted


# ====================================================================== разбиение (из задания)
def split(data, labels, column_index, t):
    left = np.where(data[:, column_index] <= t)
    right = np.where(data[:, column_index] > t)
    true_data = data[left]
    false_data = data[right]
    true_labels = labels[left]
    false_labels = labels[right]
    return true_data, false_data, true_labels, false_labels


# ====================================================================== 3) лучшее разбиение + критерии останова
def find_best_split(data, labels, min_samples_leaf=3):
    """Перебирает все признаки и пороги, возвращает (прирост, порог, индекс признака) лучшего разбиения.
    Критерий останова №1: разбиение не допускается, если в любом из потомков меньше min_samples_leaf объектов.
    Пороги берём как СЕРЕДИНЫ между соседними различными значениями (так делает sklearn)."""
    root_gini = gini(labels)
    best_gain = 0
    best_t = None
    best_index = None
    n_features = data.shape[1]
    for index in range(n_features):
        values = np.unique(data[:, index])              # отсортированные различные значения признака
        t_values = (values[:-1] + values[1:]) / 2       # середины между соседними значениями
        for t in t_values:
            true_data, false_data, true_labels, false_labels = split(data, labels, index, t)
            if len(true_labels) < min_samples_leaf or len(false_labels) < min_samples_leaf:
                continue
            current_gain = gain(true_labels, false_labels, root_gini)
            if current_gain > best_gain:
                best_gain, best_t, best_index = current_gain, t, index
    return best_gain, best_t, best_index


def build_tree(data, labels, depth=0, max_depth=None, min_samples_leaf=3, min_samples_split=2, min_gain=0.0):
    """Рекурсивное построение дерева. Критерии останова (узел становится листом, если ...):
       - max_depth:         достигнута максимальная глубина;
       - min_samples_split: в узле меньше min_samples_split объектов;
       - узел чистый:       в нём один класс (Gini = 0);
       - min_samples_leaf:  ни одно допустимое разбиение не оставляет в потомках >= min_samples_leaf объектов (см. find_best_split);
       - min_gain:          лучший прирост не больше min_gain (по умолчанию 0: «нет прироста качества»)."""
    if max_depth is not None and depth >= max_depth:
        return Leaf(data, labels)
    if len(labels) < min_samples_split:
        return Leaf(data, labels)
    if gini(labels) == 0:
        return Leaf(data, labels)
    best_gain, t, index = find_best_split(data, labels, min_samples_leaf)
    if best_gain <= min_gain:
        return Leaf(data, labels)
    true_data, false_data, true_labels, false_labels = split(data, labels, index, t)
    true_branch = build_tree(true_data, true_labels, depth + 1, max_depth, min_samples_leaf, min_samples_split, min_gain)
    false_branch = build_tree(false_data, false_labels, depth + 1, max_depth, min_samples_leaf, min_samples_split, min_gain)
    return Node(index, t, true_branch, false_branch)


# ====================================================================== предсказание (из задания)
def classify_object(obj, node):
    if isinstance(node, Leaf):
        return node.prediction
    if obj[node.index] <= node.t:
        return classify_object(obj, node.true_branch)
    else:
        return classify_object(obj, node.false_branch)


def predict(data, tree):
    classes = []
    for obj in data:
        classes.append(classify_object(obj, tree))
    return classes


def print_tree(node, spacing="", names=None):
    if isinstance(node, Leaf):
        print(spacing + "Прогноз:", node.prediction, f"(объектов в листе: {len(node.labels)})")
        return
    name = names[node.index] if names is not None else f"Индекс {node.index}"
    print(spacing + f"{name} <= {node.t:.4f}")
    print(spacing + "--> True:")
    print_tree(node.true_branch, spacing + "  ", names)
    print(spacing + "--> False:")
    print_tree(node.false_branch, spacing + "  ", names)


# ====================================================================== 4) метрика
def accuracy_metric(actual, predicted):
    """Accuracy = доля правильных ответов (в процентах), как в задании."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return np.sum(actual == predicted) / len(actual) * 100.0


# ====================================================================== вспомогательное: сравнение с sklearn
def count_nodes(node):
    if isinstance(node, Leaf):
        return 0, 1
    a, b = count_nodes(node.true_branch)
    c, d = count_nodes(node.false_branch)
    return 1 + a + c, b + d


def tree_depth(node):
    if isinstance(node, Leaf):
        return 0
    return 1 + max(tree_depth(node.true_branch), tree_depth(node.false_branch))


def same_as_sklearn(node, sk, nid=0):
    """Рекурсивно сравнивает моё дерево и sklearn: тот же признак, тот же порог, тот же прогноз в листьях."""
    t = sk.tree_
    is_leaf = t.children_left[nid] == -1
    if isinstance(node, Leaf):
        return is_leaf and node.prediction == sk.classes_[np.argmax(t.value[nid][0])]
    if is_leaf:
        return False
    return (node.index == t.feature[nid] and np.isclose(node.t, t.threshold[nid], rtol=0, atol=1e-9)
            and same_as_sklearn(node.true_branch, sk, t.children_left[nid])
            and same_as_sklearn(node.false_branch, sk, t.children_right[nid]))


def my_importance(node, data, labels, imp):
    """Важность признака = суммарное уменьшение Gini (в объектах), как у sklearn (до нормировки)."""
    if isinstance(node, Leaf):
        return
    td, fd, tl, fl = split(data, labels, node.index, node.t)
    imp[node.index] += len(labels) * gini(labels) - len(tl) * gini(tl) - len(fl) * gini(fl)
    my_importance(node.true_branch, td, tl, imp)
    my_importance(node.false_branch, fd, fl, imp)


def section(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def main():
    # -------------------------------------------------------------- 1. проверка формул на маленьком примере
    section("1. ПРОВЕРКА gini() И gain() ВРУЧНУЮ НА МАЛЕНЬКОМ ПРИМЕРЕ")
    parent = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    left, right = np.array([0, 0, 0, 0, 1]), np.array([1, 1, 1, 1, 1])
    print("Родитель: 4 объекта класса 0 и 6 объектов класса 1")
    print(f"  Gini(родитель) = 1 - (0.4^2 + 0.6^2)              = {gini(parent):.4f}   (вручную: 0.4800)")
    print(f"  Левый потомок  (4 из класса 0, 1 из класса 1)      = {gini(left):.4f}   (вручную: 1 - (0.8^2 + 0.2^2) = 0.3200)")
    print(f"  Правый потомок (5 из класса 1, чистый)             = {gini(right):.4f}   (вручную: 0)")
    print(f"  Прирост = 0.48 - (5/10*0.32 + 5/10*0)              = {gain(left, right, gini(parent)):.4f}   (вручную: 0.3200)")
    print(f"  accuracy_metric([1,0,1,1], [1,0,0,1])              = {accuracy_metric([1, 0, 1, 1], [1, 0, 0, 1]):.1f} %   (вручную: 75 %)")

    # -------------------------------------------------------------- 2. данные
    section("2. ДАННЫЕ (make_classification)")
    X, y = make_classification(n_samples=400, n_features=6, n_informative=3, n_redundant=1, n_repeated=0,
                               n_classes=2, class_sep=1.0, flip_y=0.03, random_state=DATA_SEED)
    # sklearn внутри хранит признаки в float32, поэтому для честного сравнения порогов округляем данные так же
    X = X.astype(np.float32).astype(np.float64)
    names = [f"x{i}" for i in range(X.shape[1])]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    print(f"Объектов: {len(X)}, признаков: {X.shape[1]} (3 информативных, 1 избыточный, 2 шумовых), классов: 2")
    print(f"Обучение: {len(Xtr)} (класс 1: {ytr.sum()}), тест: {len(Xte)} (класс 1: {yte.sum()})")
    print("Первые 3 объекта обучающей выборки:")
    for i in range(3):
        print("  x = [" + ", ".join(f"{v:7.3f}" for v in Xtr[i]) + f"]   класс = {ytr[i]}")

    # -------------------------------------------------------------- 3. строим дерево
    section("3. САМОПИСНОЕ ДЕРЕВО (max_depth=5, min_samples_leaf=8, min_samples_split=2, min_gain=0)")
    PARAMS = dict(max_depth=5, min_samples_leaf=8, min_samples_split=2, min_gain=0.0)
    my_tree = build_tree(Xtr, ytr, **PARAMS)
    n_nodes, n_leaves = count_nodes(my_tree)
    print(f"Узлов с разбиением: {n_nodes}, листьев: {n_leaves}, глубина: {tree_depth(my_tree)}\n")
    print_tree(my_tree, names=names)

    # -------------------------------------------------------------- 4. sklearn
    section("4. СРАВНЕНИЕ С sklearn.tree.DecisionTreeClassifier")
    sk = DecisionTreeClassifier(criterion="gini", max_depth=5, min_samples_leaf=8, min_samples_split=2,
                                random_state=SEED).fit(Xtr, ytr)
    p_my_tr, p_my_te = np.array(predict(Xtr, my_tree)), np.array(predict(Xte, my_tree))
    p_sk_tr, p_sk_te = sk.predict(Xtr), sk.predict(Xte)
    print(f"sklearn: узлов с разбиением {sk.tree_.node_count - sk.get_n_leaves()}, листьев {sk.get_n_leaves()}, глубина {sk.get_depth()}")
    print(f"Структура совпадает (признаки, пороги, листья): {same_as_sklearn(my_tree, sk)}")
    print(f"Предсказания на обучении совпадают: {bool((p_my_tr == p_sk_tr).all())}  ({(p_my_tr == p_sk_tr).sum()} из {len(ytr)})")
    print(f"Предсказания на тесте совпадают:    {bool((p_my_te == p_sk_te).all())}  ({(p_my_te == p_sk_te).sum()} из {len(yte)})")
    print(f"Accuracy обучение: моё {accuracy_metric(ytr, p_my_tr):.2f} %,  sklearn {accuracy_metric(ytr, p_sk_tr):.2f} %")
    print(f"Accuracy тест:     моё {accuracy_metric(yte, p_my_te):.2f} %,  sklearn {accuracy_metric(yte, p_sk_te):.2f} %")
    imp = np.zeros(X.shape[1]); my_importance(my_tree, Xtr, ytr, imp); imp /= imp.sum()
    print("\nВажность признаков (уменьшение Gini), моё / sklearn:")
    for i in range(X.shape[1]):
        print(f"  {names[i]}: {imp[i]:.4f} / {sk.feature_importances_[i]:.4f}")
    print(f"Максимальное расхождение важностей: {np.abs(imp - sk.feature_importances_).max():.1e}")

    # -------------------------------------------------------------- 5. разные глубины
    section("5. ПРОВЕРКА ДЛЯ РАЗНОЙ ГЛУБИНЫ (1..8 и без ограничения), min_samples_leaf=8")
    depths = [1, 2, 3, 4, 5, 6, 7, 8, None]
    rows = []
    all_ok = True
    for d in depths:
        mt = build_tree(Xtr, ytr, max_depth=d, min_samples_leaf=8)
        sk_d = DecisionTreeClassifier(max_depth=d, min_samples_leaf=8, random_state=SEED).fit(Xtr, ytr)
        a_tr, a_te = accuracy_metric(ytr, predict(Xtr, mt)), accuracy_metric(yte, predict(Xte, mt))
        s_tr, s_te = accuracy_metric(ytr, sk_d.predict(Xtr)), accuracy_metric(yte, sk_d.predict(Xte))
        ok = same_as_sklearn(mt, sk_d) and (np.array(predict(Xte, mt)) == sk_d.predict(Xte)).all()
        all_ok &= bool(ok)
        rows.append((d, a_tr, a_te, s_tr, s_te))
        print(f"  max_depth={str(d):4s}  моё: train {a_tr:6.2f}%  test {a_te:6.2f}%   sklearn: train {s_tr:6.2f}%  test {s_te:6.2f}%   совпадение: {bool(ok)}")
    print("Совпало для всех глубин:", all_ok)

    # -------------------------------------------------------------- 6. второй датасет (из ЛР4)
    section("6. ВТОРАЯ ПРОВЕРКА: датасет из ЛР4 (Healthy Meal Plan, цель is_healthy)")
    csv = None
    for p in [os.path.join(HERE, "healthy_meal_plans.csv"), os.path.join(HERE, "..", "lab4", "healthy_meal_plans.csv")]:
        if os.path.exists(p):
            csv = p; break
    if csv is None:
        print("CSV не найден (положите healthy_meal_plans.csv рядом со скриптом) - пропускаем.")
    else:
        df = pd.read_csv(csv)
        Xh = df.drop(columns=["is_healthy", "meal_name"]).to_numpy(np.float32).astype(np.float64); yh = df["is_healthy"].to_numpy()
        Xa, Xb, ya, yb = train_test_split(Xh, yh, test_size=0.2, stratify=yh, random_state=SEED)
        mt = build_tree(Xa, ya, max_depth=4, min_samples_leaf=3)
        sk_h = DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, random_state=SEED).fit(Xa, ya)
        pm, ps = np.array(predict(Xb, mt)), sk_h.predict(Xb)
        print(f"Структура совпадает: {same_as_sklearn(mt, sk_h)};  предсказания на тесте совпадают: {bool((pm == ps).all())}")
        print(f"Accuracy тест: моё {accuracy_metric(yb, pm):.2f} %,  sklearn {accuracy_metric(yb, ps):.2f} %")

    # -------------------------------------------------------------- графики
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    p = np.linspace(0, 1, 201)
    axes[0].plot(p, 1 - p ** 2 - (1 - p) ** 2, color="#3b3f8f", lw=2.5, label="Gini = 1 - p² - (1-p)²")
    axes[0].scatter([0, 0.4, 0.5, 1], [0, 0.48, 0.5, 0], color="#c0392b", zorder=3)
    axes[0].annotate("p = 0.4 -> 0.48\n(пример из раздела 1)", (0.4, 0.48), (0.05, 0.38), arrowprops=dict(arrowstyle="->"), fontsize=9)
    axes[0].annotate("максимум 0.5:\nклассы поровну", (0.5, 0.5), (0.62, 0.38), arrowprops=dict(arrowstyle="->"), fontsize=9)
    axes[0].set_xlabel("p - доля класса 1 в узле"); axes[0].set_ylabel("Gini"); axes[0].set_title("Критерий Джини для двух классов")
    axes[0].legend(loc="lower center", fontsize=9)
    # прирост по порогам лучшего признака в корне
    g0 = gini(ytr); f = my_tree.index
    vals = np.unique(Xtr[:, f]); ts = (vals[:-1] + vals[1:]) / 2
    gs = [gain(*split(Xtr, ytr, f, t)[2:], g0) if (Xtr[:, f] <= t).sum() >= 3 and (Xtr[:, f] > t).sum() >= 3 else np.nan for t in ts]
    axes[1].plot(ts, gs, color="#2e8b57", lw=1.8)
    axes[1].axvline(my_tree.t, color="#c0392b", ls="--", lw=1.3)
    axes[1].annotate(f"лучший порог\n{names[f]} <= {my_tree.t:.2f}", (my_tree.t, np.nanmax(gs)), (my_tree.t + 1.0, np.nanmax(gs) * 0.7),
                     arrowprops=dict(arrowstyle="->"), fontsize=9)
    axes[1].set_xlabel(f"порог по признаку {names[f]}"); axes[1].set_ylabel("прирост информации")
    axes[1].set_title("Корень дерева: прирост при разных порогах")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "01_gini_and_gain.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    xs = [d if d is not None else 12 for d in depths]
    ax.plot(xs, [r[1] for r in rows], "o-", color="#3b3f8f", lw=2.5, ms=8, label="моё: обучение")
    ax.plot(xs, [r[2] for r in rows], "s-", color="#e67e22", lw=2.5, ms=8, label="моё: тест")
    ax.plot(xs, [r[3] for r in rows], "x", color="k", ms=10, mew=2, label="sklearn (обучение и тест) - точки лежат ровно поверх")
    ax.plot(xs, [r[4] for r in rows], "x", color="k", ms=10, mew=2)
    ax.set_xticks(xs); ax.set_xticklabels([str(d) if d is not None else "нет\nлимита" for d in depths])
    ax.set_xlabel("max_depth"); ax.set_ylabel("accuracy, %"); ax.set_title("Точность самописного дерева и sklearn при разной глубине")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "02_depth_sweep.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    w = 0.38; idx = np.arange(X.shape[1])
    ax.bar(idx - w / 2, imp, w, color="#3b3f8f", label="моё дерево")
    ax.bar(idx + w / 2, sk.feature_importances_, w, color="#e67e22", label="sklearn")
    ax.set_xticks(idx); ax.set_xticklabels(names); ax.set_ylabel("важность"); ax.legend()
    ax.set_title("Важность признаков (суммарное уменьшение Gini): столбцы одинаковые")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "03_importance.png")); plt.close(fig)
    print("\nГрафики сохранены в", FIG)


if __name__ == "__main__":
    main()
