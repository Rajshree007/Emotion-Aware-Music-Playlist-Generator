import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx

from preprocess import prepare_dataset  
def build_similarity_graph(X, threshold=0.85):
    """
    Build a graph where songs are nodes and edges represent high similarity.
    """
    print(" Building similarity graph...")
    sim_matrix = cosine_similarity(X)
    n = sim_matrix.shape[0]
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        for j in range(i + 1, n):
            if sim_matrix[i, j] > threshold:
                G.add_edge(i, j, weight=sim_matrix[i, j])

    print(f" Graph created with {len(G.nodes)} nodes and {len(G.edges)} edges.")
    return G, sim_matrix

def cluster_songs(X, n_clusters=5):
    """
    Group songs into clusters based on normalized audio features.
    """
    print(f" Clustering songs into {n_clusters} groups...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(X)
    return cluster_labels, kmeans


def prepare_similarity_data(csv_path, nrows=1000, n_clusters=5):
    """
    Full pipeline: load → normalize → cluster → build similarity graph
    """
    df, X, scaler = prepare_dataset(csv_path, nrows=nrows)
    df['cluster'] = cluster_songs(X, n_clusters=n_clusters)[0]
    G, sim_matrix = build_similarity_graph(X)

    print("🎯 Similarity and clustering ready for playlist generation!")
    return df, G, sim_matrix


if __name__ == "__main__":
    csv_path = "/Users/devdatt/Downloads/projects/music-playlist-app/data/spotify_sample.csv"

    df, G, sim_matrix = prepare_similarity_data(csv_path, nrows=500, n_clusters=6)
    print("\n Cluster distribution:")
    print(df['cluster'].value_counts())
    print("\n Example edges in similarity graph:")
    print(list(G.edges(data=True))[:10])
