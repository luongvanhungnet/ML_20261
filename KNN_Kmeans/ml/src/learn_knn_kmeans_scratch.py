import csv
import math
import random

# 1. Load CSV using only Python's built-in csv module
def load_data(path, limit):
    X, y = [], []
    # Pick a few numeric features to keep it simple and fast
    cols = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl"]
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= limit:
                break
            X.append([float(row[c]) for c in cols])
            y.append(int(row["label"]))
    return X, y


# 2. Min-Max Scaling from scratch: (x - min) / (max - min)
def fit_minmax(X):
    n_cols = len(X[0])
    mins = [min(row[j] for row in X) for j in range(n_cols)]
    maxs = [max(row[j] for row in X) for j in range(n_cols)]
    return mins, maxs


def transform_minmax(X, mins, maxs):
    scaled = []
    for row in X:
        scaled.append([
            (row[j] - mins[j]) / (maxs[j] - mins[j]) if maxs[j] != mins[j] else 0.0
            for j in range(len(row))
        ])
    return scaled


# 3. Euclidean Distance from scratch
def euclidean_distance(a, b):
    return math.sqrt(sum((a[j] - b[j]) ** 2 for j in range(len(a))))


# 4. KNN from scratch
def knn_predict_one(X_train, y_train, x_test, k=5):
    distances = []
    for i in range(len(X_train)):
        d = euclidean_distance(X_train[i], x_test)
        distances.append((d, y_train[i]))
    distances.sort(key=lambda pair: pair[0])
    top_k = distances[:k]
    votes_1 = sum(label for _, label in top_k)
    return 1 if votes_1 > k / 2 else 0


# 5. KMeans from scratch
def kmeans(X, k=2, max_iters=10):
    random.seed(42)
    centroids = random.sample(X, k)
    clusters = [0] * len(X)

    for _ in range(max_iters):
        # Step A: Assign each point to the nearest centroid
        for i, x in enumerate(X):
            dists = [euclidean_distance(x, c) for c in centroids]
            clusters[i] = dists.index(min(dists))

        # Step B: Recompute each centroid as the mean of its assigned points
        new_centroids = []
        for c_id in range(k):
            members = [X[i] for i in range(len(X)) if clusters[i] == c_id]
            if members:
                mean_vec = [
                    sum(m[j] for m in members) / len(members)
                    for j in range(len(X[0]))
                ]
                new_centroids.append(mean_vec)
            else:
                new_centroids.append(centroids[c_id])
        centroids = new_centroids

    return clusters, centroids


if __name__ == "__main__":
    # Use a small subset so pure Python finishes in ~1 second
    X_train, y_train = load_data("dataset/unsw_nb15/UNSW_NB15_training-set.csv", 500)
    X_test, y_test = load_data("dataset/unsw_nb15/UNSW_NB15_testing-set.csv", 100)

    mins, maxs = fit_minmax(X_train)
    X_train_s = transform_minmax(X_train, mins, maxs)
    X_test_s = transform_minmax(X_test, mins, maxs)

    correct = sum(
        knn_predict_one(X_train_s, y_train, X_test_s[i], k=5) == y_test[i]
        for i in range(len(X_test_s))
    )
    print(f"KNN Accuracy (from scratch): {correct / len(X_test_s):.4f}")

    clusters, _ = kmeans(X_train_s, k=2, max_iters=10)
    print(f"KMeans cluster counts: 0 -> {clusters.count(0)}, 1 -> {clusters.count(1)}")
