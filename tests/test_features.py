import numpy as np

from threatdetect.data import FEATURES, generate_synthetic
from threatdetect.features import FlowFeaturizer


def test_transform_matches_fit_columns_and_is_finite():
    df = generate_synthetic(800, seed=1)
    f = FlowFeaturizer().fit(df)
    X = f.transform(df)
    assert X.columns.tolist() == f.columns_
    assert np.isfinite(X.to_numpy()).all()
    assert len(X.columns) > len(FEATURES)  # engineered features were added


def test_handles_degenerate_flows_without_nan():
    df = generate_synthetic(50, seed=2).copy()
    df.loc[df.index[:5], ["duration", "fwd_packets", "bwd_packets", "iat_mean", "iat_std"]] = 0.0
    X = FlowFeaturizer().fit(df).transform(df)
    assert np.isfinite(X.to_numpy()).all()


def test_no_train_serve_skew():
    """Transforming a single row gives the same numbers as inside a batch."""
    df = generate_synthetic(300, seed=3)
    f = FlowFeaturizer().fit(df)
    batch = f.transform(df).iloc[10].to_numpy()
    single = f.transform(df.iloc[[10]]).iloc[0].to_numpy()
    np.testing.assert_allclose(batch, single)
