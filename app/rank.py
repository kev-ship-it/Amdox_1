def compute_rankings(df):
    return df.sort_values("score", ascending=False)
