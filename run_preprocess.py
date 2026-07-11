from preprocess import prepare_dataset

if __name__ == "__main__":
    path = "/Users/devdatt/Downloads/projects/music-playlist-app/data/spotify_sample.csv"

    df, X, scaler = prepare_dataset(path, nrows=2000)

    print("\n Processed Data Preview:\n")
    print(df[['track_name', 'artist_name', 'duration_min', 'emotion_score']].head())

    print("\n Feature summary:\n")
    print(df.describe().T)

    print("\n🎵 Emotion Score distribution (binned):\n")
    print(df['emotion_score'].value_counts(bins=5))
