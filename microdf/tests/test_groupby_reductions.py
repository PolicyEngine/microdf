import numpy as np
import pandas as pd
import pytest

from microdf import MicroDataFrame, MicroSeries


SCALAR_ARGS = {
    "bottom_x_pct_share": ((0.5,), {}),
    "top_x_pct_share": ((0.1,), {}),
    "var": ((), {"ddof": 0}),
}
REDUCTIONS = [
    pytest.param(name, *SCALAR_ARGS.get(name, ((), {})), id=name)
    for name in MicroSeries.SCALAR_FUNCTIONS
] + [
    pytest.param("quantile", (0.25,), {}, id="quantile-scalar"),
    pytest.param("quantile", ([0.1, 0.9],), {}, id="quantile-list"),
]
SPELLINGS = ["series", "list", "frame"]
VARIATIONS = [
    "one-key",
    "two-keys",
    "unsorted",
    "missing-keys",
    "categorical-observed",
    "categorical-unobserved",
    "non-default-index",
    "duplicate-index",
    "zero-weights",
    "nan-values",
    "numeric-key",
    "as-index-false",
    "array-key",
    "non-numeric-value",
]


def make_frame(variation):
    data = {"g": ["b", "a", "b", "a", "b", "a"], "x": [2.0, 6.0, 9.0, 4.0, 11.0, 1.0]}
    data["y"] = [30.0, 25.0, 20.0, 15.0, 10.0, 5.0]
    weights = [2, 7, 1, 4, 8, 3]
    keys, index, options = ["g"], None, {}
    if variation in {"two-keys", "missing-keys"}:
        keys.append("h")
        data["h"] = [1, 2, 1, 2, 2, 1]
    if variation == "unsorted":
        options["sort"] = False
    if variation == "missing-keys":
        data["g"][2] = None
        data["h"][3] = np.nan
        options["dropna"] = False
    if variation.startswith("categorical"):
        data["g"] = pd.Categorical(data["g"], categories=["a", "b", "unused"])
        options["observed"] = variation == "categorical-observed"
    if variation == "non-default-index":
        index = pd.Index([30, 10, 70, 50, 90, 20], name="row")
    if variation == "duplicate-index":
        index = pd.Index([30, 30, 70, 70, 90, 30], name="row")
    if variation == "zero-weights":
        weights[::2] = [0, 0, 0]
    if variation == "nan-values":
        data["x"][2] = np.nan
    if variation == "numeric-key":
        data["g"] = [2, 1, 2, 1, 2, 1]
    if variation == "as-index-false":
        options["as_index"] = False
    if variation == "non-numeric-value":
        data["text"] = ["example"] * 6
    return MicroDataFrame(data, index=index, weights=weights), keys, options


def select(grouped, spelling, column="x"):
    if spelling == "series":
        return grouped[column]
    if spelling == "list":
        return grouped[[column]]
    return grouped


def masks(frame, keys, groups):
    for group in groups:
        values = (group,) if len(keys) == 1 else group
        mask = np.ones(len(frame), dtype=bool)
        for key, value in zip(keys, values):
            key_values = pd.Series(frame[key])
            match = key_values.isna() if pd.isna(value) else key_values.eq(value)
            mask &= match.to_numpy()
        yield mask


def masked_reduction(frame, keys, groups, index, columns, name, args, kwargs):
    result = {}
    for column in columns:
        series = frame[column]
        values = [
            getattr(series[mask], name)(*args, **kwargs)
            for mask in masks(frame, keys, groups)
        ]
        if name == "quantile" and isinstance(args[0], list):
            values = np.concatenate(values)
        result[column] = pd.Series(values, index=index)
    return pd.DataFrame(result)


@pytest.mark.parametrize("variation", VARIATIONS)
@pytest.mark.parametrize("spelling", SPELLINGS)
@pytest.mark.parametrize("name,args,kwargs", REDUCTIONS)
def test_reductions_match_masked_groups(variation, spelling, name, args, kwargs):
    frame, keys, options = make_frame(variation)
    columns = ["x", "y"] if spelling == "frame" else ["x"]
    indexed_options = {**options, "as_index": True}
    results = []
    # Reverse rows and weights together. Keep source labels, including duplicates.
    reversed_frame = frame.iloc[::-1]
    pd.testing.assert_series_equal(reversed_frame.weights, frame.weights.iloc[::-1])
    for ordered in (frame, reversed_frame):
        original = pd.DataFrame(ordered).copy(deep=True)
        weights = ordered.weights.copy(deep=True)
        by = keys[0] if len(keys) == 1 else keys
        if variation == "array-key":
            by = original["g"].to_numpy()
        plain_groupby = original.groupby(by, **indexed_options)
        groups = plain_groupby.size().index
        # pandas supplies result labels and order. Values come from the masks.
        index = groups
        if name == "quantile" and isinstance(args[0], list):
            index = plain_groupby["x"].quantile(args[0]).index
        grouped = ordered.groupby(by, **options)
        pd.testing.assert_index_equal(ordered.columns, original.columns)
        pd.testing.assert_series_equal(ordered.weights, weights)
        method = getattr(select(grouped, spelling), name)
        if variation == "zero-weights" and name == "mean":
            # The masked MicroSeries raises when np.average sees zero total weight.
            with pytest.raises(ZeroDivisionError, match="Weights sum to zero"):
                masked_reduction(
                    ordered, keys, groups, index, columns, name, args, kwargs
                )
            with pytest.raises(ZeroDivisionError, match="Weights sum to zero"):
                method(*args, **kwargs)
        else:
            expected = masked_reduction(
                ordered, keys, groups, index, columns, name, args, kwargs
            )
            actual = method(*args, **kwargs)
            if not options.get("as_index", True):
                # Use named grouping columns and a RangeIndex, as with pandas.
                flattened = expected.reset_index()
                pd.testing.assert_frame_equal(actual, flattened, check_dtype=False)
                actual = actual.set_index(
                    list(flattened.columns[: expected.index.nlevels])
                )
            elif spelling == "series":
                pd.testing.assert_series_equal(
                    actual, expected["x"].rename(None), check_dtype=False
                )
                actual = actual.to_frame("x")
            else:
                pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
            results.append(actual.sort_index())
        pd.testing.assert_frame_equal(pd.DataFrame(ordered), original)
        pd.testing.assert_series_equal(ordered.weights, weights)
    if results:
        pd.testing.assert_frame_equal(*results)


@pytest.mark.parametrize("spelling", SPELLINGS)
@pytest.mark.parametrize("name", MicroSeries.VECTOR_FUNCTIONS)
@pytest.mark.parametrize("unequal", [False, True], ids=["equal-size", "unequal-size"])
def test_grouped_vectors_match_masked_groups(spelling, name, unequal):
    keys = ["b", "a", "b", "b" if unequal else "a"]
    values = [2.0, 5.0, np.nan if unequal else 2.0, 1.0]
    frame = MicroDataFrame(
        {"g": keys, "x": values},
        index=[40, 10, 40, 70],
        weights=[2, 3, 7, 5],
    )
    # Vector output uses group-local positions even with duplicate source labels.
    # The unequal-size case also has a missing value.
    result = getattr(select(frame.groupby("g"), spelling), name)()
    values, labels = [], []
    for key in ("a", "b"):
        subset = frame["x"][pd.Series(frame["g"]).eq(key).to_numpy()]
        expected = getattr(subset, name)()
        values.extend(np.asarray(expected))
        labels.extend((key, position) for position in range(len(subset)))
    expected = pd.Series(
        values, index=pd.MultiIndex.from_tuples(labels, names=["g", None])
    )
    if spelling == "series":
        pd.testing.assert_series_equal(result, expected)
    else:
        pd.testing.assert_frame_equal(result, expected.to_frame("x"))


@pytest.mark.parametrize("spelling", ["list", "frame"])
def test_frame_quantile_uses_group_weights(spelling):
    frame = MicroDataFrame({"g": [1, 1], "x": [1, 9]}, weights=[3, 1])
    result = select(frame.groupby("g"), spelling).quantile(0.25)
    assert result.loc[1, "x"] == 1


def test_grouped_quantile_accepts_list_by_keyword():
    frame = MicroDataFrame({"g": ["a", "a"], "x": [1, 9]}, weights=[3, 1])
    result = frame.groupby("g")["x"].quantile(q=[0.1, 0.9])
    assert result.index.tolist() == [("a", 0.1), ("a", 0.9)]
    assert result.tolist() == [1, 9]


def test_grouped_sum_excludes_the_numeric_key():
    frame = MicroDataFrame({"g": [1], "x": [3]}, weights=[2])
    assert frame.groupby("g").sum().to_dict() == {"x": {1: 6}}


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_grouped_sum_keeps_key_column_with_as_index_false(spelling):
    frame = MicroDataFrame({"g": ["a"], "x": [3]}, weights=[2])
    result = select(frame.groupby("g", as_index=False), spelling).sum()
    assert result.to_dict("list") == {"g": ["a"], "x": [6]}


@pytest.mark.parametrize("column", ["__tmp_weights", "sum", 5])
def test_grouped_sum_handles_column_labels(column):
    frame = MicroDataFrame({"g": ["a"], column: [3]}, weights=[2])
    assert frame.groupby("g").sum().to_dict() == {column: {"a": 6}}
