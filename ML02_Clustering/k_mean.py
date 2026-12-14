import numpy as np
from sklearn.cluster import KMeans


def run_kmeans(
    X,
    n_clusters=2,
    init="k-means++",
    n_init=10,
    max_iter=300,
    random_state=42,
):
    X_arr = np.asarray(X, dtype=np.float64)
    if n_clusters < 2 or n_clusters >= len(X_arr):
        raise ValueError(
            f"ค่า n_clusters ({n_clusters}) ต้องมีค่าอย่างน้อย 2 และน้อยกว่าจำนวนตัวอย่าง ({len(X_arr)})"
        )

    model = KMeans(
        n_clusters=n_clusters,
        init=init,
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_state,
    )
    labels = model.fit_predict(X_arr)
    centroids = model.cluster_centers_
    inertia = float(model.inertia_)

    return labels, centroids, inertia, model