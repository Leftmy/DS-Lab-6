import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

sns.set_style('whitegrid')


def load_data(red_path: str, white_path: str) -> pd.DataFrame:
    """
    Loading and merging red and white wine datasets.

    Note: Don't forget to add the 'type' attribute.
    """
    def read_wine(path: str, wine_type: str) -> pd.DataFrame:
        # The UCI files use semicolons; accepting comma-separated files too makes
        # the helper useful with small sample datasets as well.
        frame = pd.read_csv(path, sep=None, engine='python')
        frame = frame.dropna(how='all').copy()
        frame['type'] = wine_type
        return frame

    red = read_wine(red_path, 'red')
    white = read_wine(white_path, 'white')
    return pd.concat([red, white], ignore_index=True, sort=False).dropna().reset_index(drop=True)


def remove_outliers(df: pd.DataFrame, features: pd.Index) -> pd.DataFrame:
    """Removing outliers from a dataset using the IQR method."""
    df_clean = df.copy()

    columns = list(features.columns) if isinstance(features, pd.DataFrame) else list(features)
    columns = [column for column in columns if column in df_clean.columns]
    if columns:
        keep = pd.Series(True, index=df_clean.index)
        for column in columns:
            values = pd.to_numeric(df_clean[column], errors='coerce')
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            # A constant feature has no outliers by the IQR rule.
            if pd.isna(iqr):
                continue
            keep &= values.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        df_clean = df_clean.loc[keep].copy()

    return df_clean


def encode_categorical_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Encoding of categorical variables."""
    data_encoded = data.copy()

    categorical = data_encoded.select_dtypes(include=['object', 'category', 'bool']).columns
    if len(categorical):
        data_encoded = pd.get_dummies(data_encoded, columns=list(categorical), dtype=int)

    return data_encoded


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Standartization (scaling) of features"""
    scaler = StandardScaler()
    train_values = scaler.fit_transform(X_train)
    if X_test is None:
        return train_values
    return train_values, scaler.transform(X_test)


def apply_pca(X: pd.DataFrame) -> np.ndarray:
    """
    Application of the principal component analysis (PCA) method.
    """
    X_scaled = scale_features(X)

    X_pca = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
    return X_pca


def perform_clustering(X_pca: np.ndarray) -> dict[str, float | np.ndarray]:
    """Performing clustering based on PCA results."""
    # K-means
    n_samples = len(X_pca)
    if n_samples < 2:
        raise ValueError('At least two samples are required for clustering.')
    n_clusters = min(2, n_samples)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X_pca)

    # Model evaluation
    score = silhouette_score(X_pca, labels) if len(np.unique(labels)) > 1 else 0.0
    results = {'labels': labels, 'silhouette_score': float(score)}

    return results


def main():
    # Loading data
    data = load_data('winequality-red.csv', 'winequality-white.csv')

    # Removing outliers
    features = data.columns[:-2]  # Without 'quality' and 'type'
    data = remove_outliers(data, features)

    # Encoding categorical variables
    data = encode_categorical_variables(data)

    # Unsupervised learning task
    X_features = data.drop(['quality'], axis=1)
    X_pca = apply_pca(X_features)
    clustering_results = perform_clustering(X_pca)
    print("\nClustering Results:")
    print(f"Silhouette coefficient: {clustering_results['silhouette_score']:.4f}")

    # Visualization of clusters
    plt.figure(figsize=(10, 7))
    sns.scatterplot(x=X_pca[:, 0],
                    y=X_pca[:, 1],
                    hue=clustering_results['labels'],
                    palette='viridis')
    plt.title('K-means Clustering')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.show()


if __name__ == "__main__":
    main()
