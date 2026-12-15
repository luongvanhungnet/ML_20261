import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# 1. Load train and test datasets
train = pd.read_csv("dataset/unsw_nb15/UNSW_NB15_training-set.csv")
test = pd.read_csv("dataset/unsw_nb15/UNSW_NB15_testing-set.csv")

# 2. Keep only numeric features (drop id and target columns)
drop_cols = ["id", "attack_cat", "label"]
num_cols = [
    c for c in train.columns
    if c not in drop_cols and pd.api.types.is_numeric_dtype(train[c])
]

X_train = train[num_cols].fillna(0)
y_train = train["label"]
X_test = test[num_cols].fillna(0)
y_test = test["label"]

# 3. Scale features (important for distance-based models)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Run KNN (Supervised: uses y_train labels)
knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)
print("KNN Test Accuracy:", round(accuracy_score(y_test, y_pred), 4))

# 5. Run KMeans (Unsupervised: no labels used)
kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
clusters = kmeans.fit_predict(X_train_scaled)
sil = silhouette_score(X_train_scaled[:5000], clusters[:5000])
print("KMeans Silhouette (5k sample):", round(sil, 4))
