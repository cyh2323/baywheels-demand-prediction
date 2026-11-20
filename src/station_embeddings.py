"""Learn station co-occurrence embeddings and clusters from training trips."""

import logging
from typing import Iterable

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

from src.config import PROCESSED_DATA_DIR


VECTOR_SIZE = 16
TRAIN_END = pd.Timestamp("2026-09-01")


def load_station_metadata() -> pd.DataFrame:
    """Load the full valid station list and metadata from the hourly panel."""
    panel_path = PROCESSED_DATA_DIR / "hourly_station_demand.parquet"
    panel = pd.read_parquet(
        panel_path,
        columns=[
            "station_id",
            "station_lat",
            "station_lon",
            "weather_region",
            "capacity",
        ],
    )
    stations = (
        panel.drop_duplicates(subset=["station_id"])
        .dropna(subset=["station_id"])
        .sort_values("station_id")
        .reset_index(drop=True)
    )
    stations["station_id"] = stations["station_id"].astype(str)
    return stations


def load_training_trips(valid_station_ids: set[str]) -> pd.DataFrame:
    """Load and strictly filter trips to the training period."""
    trips_path = PROCESSED_DATA_DIR / "cleaned_trips.parquet"
    trips = pd.read_parquet(
        trips_path,
        columns=[
            "started_at",
            "start_station_id",
            "end_station_id",
            "rideable_type",
        ],
    )
    trips["started_at"] = pd.to_datetime(
        trips["started_at"], format="mixed", errors="coerce"
    )
    trips["start_station_id"] = trips["start_station_id"].astype("string")
    trips["end_station_id"] = trips["end_station_id"].astype("string")

    training = trips.loc[
        (trips["started_at"] < TRAIN_END)
        & trips["start_station_id"].isin(valid_station_ids)
        & trips["end_station_id"].isin(valid_station_ids)
    ].copy()
    training = training.dropna(
        subset=["started_at", "start_station_id", "end_station_id"]
    )
    training["region_hour"] = training["started_at"].dt.floor("h")
    return training.sort_values("started_at").reset_index(drop=True)


def build_training_corpus(
    trips: pd.DataFrame,
    station_metadata: pd.DataFrame,
) -> list[list[str]]:
    """Build direct trip walks and short regional hourly station chains."""
    region_by_station = station_metadata.set_index("station_id")[
        "weather_region"
    ].to_dict()

    corpus: list[list[str]] = []
    logging.info("Adding direct start-to-end trip pairs")
    for start_station, end_station in zip(
        trips["start_station_id"],
        trips["end_station_id"],
    ):
        corpus.append([str(start_station), str(end_station)])

    trips = trips.copy()
    trips["weather_region"] = trips["start_station_id"].map(region_by_station)
    trips = trips.dropna(subset=["weather_region"])

    logging.info("Adding regional hourly chains")
    chains: dict[tuple[str, pd.Timestamp], list[str]] = {}
    for row in trips.itertuples(index=False):
        bucket = (str(row.weather_region), row.region_hour)
        chain = chains.setdefault(bucket, [])
        start_station = str(row.start_station_id)
        end_station = str(row.end_station_id)
        chain.extend([start_station, end_station])

    # Restrict each chain to 24 visited station names and step through it
    # in overlapping windows so its size cannot grow unboundedly.
    for chain in chains.values():
        for start in range(0, len(chain), 12):
            walk = chain[start : start + 24]
            if len(walk) >= 2:
                corpus.append(walk)

    return corpus


def train_station_embeddings(
    valid_station_ids: Iterable[str],
    corpus: list[list[str]],
) -> pd.DataFrame:
    """Train Skip-gram Word2Vec and extract vectors for every valid station."""
    station_ids = list(valid_station_ids)
    if not corpus:
        raise ValueError("No Skip-gram training corpus was constructed")

    model = Word2Vec(
        sentences=corpus,
        sg=1,
        vector_size=VECTOR_SIZE,
        window=3,
        min_count=1,
        workers=4,
        seed=42,
    )

    vectors = np.zeros((len(station_ids), VECTOR_SIZE), dtype=np.float32)
    for row_index, station_id in enumerate(station_ids):
        if station_id in model.wv:
            vectors[row_index] = model.wv[station_id].astype(np.float32)

    embeddings = pd.DataFrame(vectors)
    embeddings.columns = [f"emb_{index}" for index in range(VECTOR_SIZE)]
    embeddings.insert(0, "station_id", station_ids)
    return embeddings


def cluster_and_reduce(embeddings: pd.DataFrame) -> pd.DataFrame:
    """L2-normalize embeddings, cluster them, and add PCA coordinates."""
    embedding_columns = [f"emb_{index}" for index in range(VECTOR_SIZE)]
    embedding_matrix = embeddings.loc[:, embedding_columns].to_numpy(
        dtype=np.float32
    )
    normalized = normalize(embedding_matrix)

    kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(normalized)

    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(normalized).astype(np.float32)

    result = embeddings.copy()
    result["station_cluster"] = cluster_labels.astype(np.int8)
    result["pca_1"] = coordinates[:, 0]
    result["pca_2"] = coordinates[:, 1]

    column_order = [
        "station_id",
        "station_cluster",
        "pca_1",
        "pca_2",
        *embedding_columns,
    ]
    return result.loc[:, column_order]


def print_cluster_summary(
    station_metadata: pd.DataFrame,
    station_embeddings: pd.DataFrame,
) -> None:
    """Print cluster sizes and representative stations."""
    summarized = station_embeddings.merge(
        station_metadata,
        on="station_id",
        how="left",
        validate="one_to_one",
    )
    print("\nStation Embedding Cluster Summary")
    for cluster in sorted(summarized["station_cluster"].unique()):
        cluster_rows = summarized.loc[
            summarized["station_cluster"] == cluster
        ]
        sample_ids = ", ".join(
            cluster_rows["station_id"].head(12).tolist()
        )
        print(
            f"Cluster {cluster}: {len(cluster_rows)} stations "
            f"| Regions: {cluster_rows['weather_region'].value_counts().to_dict()} "
            f"| Sample stations: {sample_ids}"
        )


def main() -> None:
    """Run the Station2Vec training and clustering pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.info("Loading valid station metadata")
    station_metadata = load_station_metadata()
    valid_station_ids = set(station_metadata["station_id"].tolist())

    logging.info("Loading training trips")
    training_trips = load_training_trips(valid_station_ids)
    logging.info("Using %d training trips", len(training_trips))

    logging.info("Building direct and regional hourly station corpus")
    corpus = build_training_corpus(training_trips, station_metadata)
    logging.info("Built %d Skip-gram sentences", len(corpus))

    logging.info("Training 16-dimensional Skip-gram model")
    embeddings = train_station_embeddings(valid_station_ids, corpus)
    embeddings = cluster_and_reduce(embeddings)

    output_path = PROCESSED_DATA_DIR / "station_embeddings.parquet"
    embeddings.to_parquet(output_path, index=False)
    logging.info("Saved station embeddings to %s", output_path)
    print_cluster_summary(station_metadata, embeddings)


if __name__ == "__main__":
    main()