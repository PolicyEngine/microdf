"""Hold row weights to their source positions through pandas row operations."""

import numpy as np
import pandas as pd
import pytest

from microdf import MicroDataFrame, MicroSeries


@pytest.mark.parametrize("target", [[1, 0], [1]])
def test_reindex_rows_and_columns_preserves_weights(target):
    source = MicroDataFrame({"row_id": [0, 1], "key": [0, 0]}, weights=[1000, 1001])

    result = source.reindex(index=target, columns=["key", "row_id"])

    assert list(result.columns) == ["key", "row_id"]
    np.testing.assert_array_equal(result["row_id"], target)
    np.testing.assert_array_equal(result.weights.to_numpy(), 1000 + np.array(target))
    assert result.weights.index.equals(result.index)


def test_reindex_rows_and_columns_rejects_new_rows():
    source = MicroDataFrame({"row_id": [0, 1], "key": [0, 0]}, weights=[1000, 1001])

    with pytest.raises(ValueError, match="propagate weights"):
        source.reindex(index=[1, 2], columns=["key", "row_id"])


@pytest.mark.parametrize("kind", [MicroDataFrame, MicroSeries])
def test_pandas_merge_rejects_weight_loss(kind):
    if kind is MicroDataFrame:
        left = kind({"row_id": [0, 1], "key": [0, 0]}, weights=[1000, 1001])
    else:
        left = kind([0, 1], name="key", weights=[1000, 1001])
    right = MicroDataFrame({"join_key": [0, 1, 0, 1]}, weights=[1002, 1003, 1004, 1005])

    with pytest.raises(ValueError, match=r"MicroDataFrame\.merge"):
        pd.merge(left, right, left_on="key", right_on="join_key")


def test_merge_distinguishes_a_missing_weight_from_an_unmatched_row():
    left = MicroDataFrame({"row_id": [0, 1], "key": [0, 0]}, weights=[np.nan, 1001])
    right = pd.DataFrame({"key": [0, 0, 1]})

    result = left.merge(right, on="key", how="outer")

    np.testing.assert_array_equal(result["row_id"], [0, 0, 1, 1, np.nan])
    np.testing.assert_array_equal(
        result.weights.to_numpy(), [np.nan, np.nan, 1001, 1001, 0]
    )
    assert result.weights.index.equals(result.index)
