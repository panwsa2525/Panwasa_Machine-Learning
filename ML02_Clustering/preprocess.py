import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def preprocess_ecg_data(X, standardize=True, n_components=None, random_state=42):
    X_clean = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    scaler = None
    if standardize:
        scaler = StandardScaler()
        X_processed = scaler.fit_transform(X_clean)
    else:
        X_processed = X_clean

    pca = None
    if n_components is not None and n_components > 0:
        max_comp = min(X_processed.shape[0], X_processed.shape[1])
        comp = min(n_components, max_comp)
        pca = PCA(n_components=comp, random_state=random_state)
        X_processed = pca.fit_transform(X_processed)

    return X_processed, scaler, pca


def get_pca_2d(X, random_state=42):
    X_clean = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n_samples, n_features = X_clean.shape
    if n_samples < 2 or n_features < 2:
        return X_clean[:, : min(2, n_features)]
    pca_2d = PCA(n_components=2, random_state=random_state)
    return pca_2d.fit_transform(X_clean)