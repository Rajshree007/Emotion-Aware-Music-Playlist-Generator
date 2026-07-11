import pandas as pd
import numpy as np
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import random

def emotion_to_numeric(emotion):
    mapping = {
        "happy": 0.9, "excited": 0.8, "calm": 0.5, "sad": 0.2, "angry": 0.1
    }
    return mapping.get(emotion.lower(), 0.5)

def get_cluster_from_emotion(df, emotion_input):
    if not emotion_input or emotion_input.strip() == "":
        return None
    
    emotion_value = emotion_to_numeric(emotion_input)
    mean_valence = df.groupby("cluster")["valence"].mean()
    closest_cluster = abs(mean_valence - emotion_value).idxmin()
    return closest_cluster

def build_similarity_graph(df, features):
    if df.empty or len(df) < 2:
        return nx.Graph()
    X = df[features].values
    track_names = df['track_name'].values
    similarity_matrix = cosine_similarity(X)
    threshold = 0.7
    rows, cols = np.where(np.triu(similarity_matrix, k=1) > threshold)
    G = nx.Graph()
    G.add_nodes_from(track_names)
    edges_with_weights = zip(track_names[rows], track_names[cols], similarity_matrix[rows, cols])
    G.add_weighted_edges_from(edges_with_weights)
    
    return G
def generate_playlist_knapsack(df, max_duration_min):
    df = df.copy()
    df["score"] = df["emotion_score"] * 0.7 + (df["popularity"] / 100.0) * 0.3
    n = len(df)
    durations = df["duration_min"].values
    values = df["score"].values
    W = int(max_duration_min * 10)
    wt = (durations * 10).astype(int)
    dp = np.zeros((n + 1, W + 1))
    for i in range(1, n + 1):
        for w in range(W + 1):
            if wt[i - 1] <= w:
                dp[i, w] = max(dp[i - 1, w], dp[i - 1, w - wt[i - 1]] + values[i - 1])
            else:
                dp[i, w] = dp[i - 1, w]
    w = W
    selected_indices = []
    for i in range(n, 0, -1):
        if dp[i, w] != dp[i - 1, w]:
            selected_indices.append(i - 1)
            w -= wt[i - 1]
    playlist_df = df.iloc[selected_indices].sort_index()
    return playlist_df

def order_playlist_using_graph(G, playlist_df):
    if G.number_of_nodes() == 0 or len(playlist_df) < 2:
        return playlist_df

    songs = playlist_df["track_name"].tolist()
    subgraph = G.subgraph(songs)
    ordered_songs = []

    if not songs:
        return playlist_df

    current_song = songs[0]
    ordered_songs.append(current_song)
    remaining_songs = set(songs) - {current_song}

    while remaining_songs:
        last_song = ordered_songs[-1]
        
        best_next_song = None
        max_weight = -1
        
        neighbors = set(subgraph.neighbors(last_song)) & remaining_songs
        
        for neighbor in neighbors:
            weight = subgraph[last_song][neighbor]["weight"]
            if weight > max_weight:
                max_weight = weight
                best_next_song = neighbor
        
        if best_next_song is None:
            best_next_song = random.choice(list(remaining_songs))
            
        ordered_songs.append(best_next_song)
        remaining_songs.remove(best_next_song)

    ordered_df = playlist_df.set_index("track_name").loc[ordered_songs].reset_index()
    return ordered_df

def generate_smart_playlist(df, user_emotion=None, artist=None, max_duration_min=30):
    features = [f'norm_{c}' for c in ['danceability', 'energy', 'valence', 'tempo']]
    if "cluster" not in df.columns:
        raise ValueError("DataFrame must contain a 'cluster' column. Run precompute.py first.")
    selected_cluster = get_cluster_from_emotion(df, user_emotion)

    if selected_cluster is not None:
        filtered_df = df[df["cluster"] == selected_cluster].copy()
    else:
        filtered_df = df.copy()

    if artist and artist.strip() != "":
        filtered_df = filtered_df[filtered_df["artist_name"].str.contains(artist, case=False, na=False)]

    if not user_emotion and not artist:
        sample_size = min(15, len(df))
        random_playlist = df.sample(n=sample_size)
        random_playlist["source"] = "random_selection"
        return random_playlist

    if filtered_df.empty:
        return pd.DataFrame()

    G = build_similarity_graph(filtered_df, features)

    playlist_df = generate_playlist_knapsack(filtered_df, max_duration_min)
    ordered_playlist = order_playlist_using_graph(G, playlist_df)

    ordered_playlist["source"] = "smart_clustered"
    return ordered_playlist