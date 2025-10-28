import argparse, os
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

def make_sample_data(
    n_samples: int = 1000,
    n_features: int = 10,
    n_categorical: int = 3,
    max_nan_rate: float = 0.5,
    **kwargs
) -> pd.DataFrame:
    """
    Make sample data consisting of continuous and categorical features with some rate of NaNs.
    Parameters
    ----------
    n_samples : int
        number of rows in generated data.
    n_features : int
        number of feature columns
    n_categorical : int
        number of columns to convert to categorical
    max_nan_rate : float
        maximum fraction of rows that will be Null

    Other Parameters
    ----------------
    See sklearn.datasets.make_classification for other parameters

    Returns
    -------
    pd.DataFrame
    """ 

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=5,
        n_redundant=2,
        **kwargs,
    )
    feature_names = [f"var{i}" for i in range(n_features)]
    df = pd.DataFrame(data=X, columns=feature_names)
    df["target"] = y

    cat_feats = np.random.choice(feature_names, n_categorical, replace=False)
    for feat in cat_feats:
        n_quantiles = np.random.choice([2, 3, 4, 5])
        labels = list("abcde")[:n_quantiles]
        df[feat] = pd.qcut(df[feat], q=n_quantiles, labels=labels)

    nan_rates = max_nan_rate * np.random.uniform(size=len(feature_names)) 
    for i, feat in enumerate(feature_names):         
        to_nan_ix = df.sample(frac=nan_rates[i]).index         
        df.loc[to_nan_ix, feat] = np.nan 
    return df 


df = make_sample_data() 

base_dir = os.path.dirname(os.path.dirname(__file__))      
out_path = os.path.join(base_dir, "data", "example.csv")  
os.makedirs(os.path.dirname(out_path), exist_ok=True)
df.to_csv(out_path, index=False)
