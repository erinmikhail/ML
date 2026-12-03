import numpy as np
from collections import Counter
from math import ceil
from numbers import Integral, Real


def find_best_split(feature_vector, target_vector, min_samples_leaf=1):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    # ╰( ͡° ͜ʖ ͡° )つ──☆*:・ﾟ
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector)
    n = len(feature_vector)

    order = np.argsort(feature_vector, kind="stable")
    values = feature_vector[order]
    left_size = np.arange(1, n)
    right_size = n - left_size
    candidates = (
        (values[:-1] < values[1:])
        & (left_size >= min_samples_leaf)
        & (right_size >= min_samples_leaf)
    )
    if not candidates.any():
        return np.array([]), np.array([]), None, None

    lower = values[:-1][candidates]
    upper = values[1:][candidates]
    thresholds = lower / 2 + upper / 2
    thresholds = np.where(thresholds > lower, thresholds, upper)
    prefix = np.cumsum(target_vector[order])
    left_positive = prefix[:-1][candidates]
    right_positive = prefix[-1] - left_positive
    left_size = left_size[candidates]
    right_size = right_size[candidates]

    p_left = left_positive / left_size
    p_right = right_positive / right_size
    gini_left = 2 * p_left * (1 - p_left)
    gini_right = 2 * p_right * (1 - p_right)
    scores = -(left_size * gini_left + right_size * gini_right) / n
    best = np.argmax(np.round(scores, 15))
    return thresholds, scores, thresholds[best], scores[best]


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if len(sub_y) < self._split_size or (
            self._max_depth is not None and depth >= self._max_depth
        ):
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    if key in clicks:
                        current_click = clicks[key]
                    else:
                        current_click = 0
                    ratio[key] = current_click / current_count
                sorted_categories = sorted(ratio, key=ratio.get)
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                feature_vector = np.array([categories_map[x] for x in sub_X[:, feature]])
            else:
                raise ValueError

            _, _, threshold, gini = find_best_split(feature_vector, sub_y, self._leaf_size)
            if threshold is None:
                continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        # ╰( ͡° ͜ʖ ͡° )つ──☆*:・ﾟ
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            go_left = x[feature] < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]

        child = node["left_child"] if go_left else node["right_child"]
        return self._predict_node(x, child)

    @staticmethod
    def _min_count(value, total, minimum, name):
        if value is None:
            return minimum
        if isinstance(value, Integral):
            if value >= minimum:
                return value
        elif isinstance(value, Real) and (
            0 < value < 1 or (name == "min_samples_split" and value == 1)
        ):
            return max(minimum, ceil(total * value))
        raise ValueError(f"Недопустимое значение {name}: {value}")

    def fit(self, X, y):
        if self._max_depth is not None and (
            not isinstance(self._max_depth, Integral) or self._max_depth < 1
        ):
            raise ValueError("max_depth должен быть положительным целым числом или None")

        self._leaf_size = self._min_count(self._min_samples_leaf, len(y), 1, "min_samples_leaf")
        self._split_size = max(
            self._min_count(self._min_samples_split, len(y), 2, "min_samples_split"),
            2 * self._leaf_size,
        )
        tree = {}
        self._fit_node(X, y, tree)
        self._tree = tree

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
