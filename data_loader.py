import pandas as pd

def load_spotify_csv(path: str, nrows: int = None) -> pd.DataFrame:
    df = pd.read_csv(path, nrows=nrows)

    possible_cols = {
        'track_name': ['track_name', 'name'],
        'artist_name': ['artist_name', 'artists'],
        'duration_ms': ['duration_ms'],
        'danceability': ['danceability'],
        'energy': ['energy'],
        'valence': ['valence'],
        'tempo': ['tempo'],
        'acousticness': ['acousticness'],
        'speechiness': ['speechiness'],
        'instrumentalness': ['instrumentalness'],
        'popularity': ['popularity']
    }

    rename_map = {}
    for std, variants in possible_cols.items():
        for c in variants:
            if c in df.columns:
                rename_map[c] = std
                break
    df = df.rename(columns=rename_map)

    keep_cols = list(rename_map.values())
    df = df[keep_cols].dropna()


    df['duration_min'] = df['duration_ms'] / 60000.0
    df = df.drop(columns=['duration_ms'])

    return df