import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def normalize_features(df: pd.DataFrame, feature_cols):
    scaler = MinMaxScaler()
    norm_values = scaler.fit_transform(df[feature_cols])
    norm_df = pd.DataFrame(norm_values, columns=[f'norm_{c}' for c in feature_cols])
    df = pd.concat([df.reset_index(drop=True), norm_df], axis=1)
    return df, scaler

def compute_emotion_score(df: pd.DataFrame,
                          valence_col='norm_valence',
                          energy_col='norm_energy') -> pd.DataFrame:
    df['emotion_score'] = 0.6 * df[valence_col] + 0.4 * df[energy_col]
    return df