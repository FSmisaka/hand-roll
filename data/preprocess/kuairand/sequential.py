from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import DEFAULT_TEST_DATE, MAIN_TAB_SET, get_feature_files, get_log_files, get_variant_dir


class HistoryWindow:
    def __init__(self, values, starts, ends, length, query_times=None):
        self.values = values
        self.starts = starts
        self.ends = ends
        self.length = length
        self.query_times = query_times

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, rows):
        if isinstance(rows, slice):
            rows = np.arange(*rows.indices(len(self)))
        indices = self.ends[rows, None] - np.arange(self.length, 0, -1)
        mask = indices >= self.starts[rows, None]
        values = np.take(self.values, np.where(mask, indices, len(self.values) - 1))
        if self.query_times is not None:
            seconds = np.maximum(self.query_times[rows, None] - values, 0) // 1000
            values = 1 + np.floor(np.log2(1 + seconds)).astype(np.int64)
        return np.where(mask, values, 0)

    def subset(self, size):
        times = self.query_times[:size] if self.query_times is not None else None
        return HistoryWindow(self.values, self.starts[:size], self.ends[:size], self.length, times)


def _read_logs(folder, filenames, columns):
    return pd.concat(
        [pd.read_csv(folder / name, usecols=list(columns), dtype=columns) for name in filenames],
        ignore_index=True,
    )


@lru_cache(maxsize=1)
def _behavior_log(folder, variant):
    paths = get_log_files(variant)
    columns = {
        "user_id": np.int32, "video_id": np.int32, "date": np.int32,
        "time_ms": np.int64, "is_click": np.int8, "tab": np.int8,
    }
    early = _read_logs(folder, paths["standard_early"], columns)
    later = _read_logs(folder, paths["standard_late"], columns)
    exposures = later[later["tab"].isin(MAIN_TAB_SET)].drop(columns="tab").sort_values("time_ms", kind="stable")
    click_columns = ["user_id", "video_id", "time_ms"]
    behavior = pd.concat(
        [early.loc[early["is_click"].eq(1), click_columns],
         later.loc[later["is_click"].eq(1), click_columns]],
        ignore_index=True,
    ).sort_values(["user_id", "time_ms"], kind="stable")

    train_items = pd.Index(np.union1d(early["video_id"], later.loc[later["date"] < DEFAULT_TEST_DATE, "video_id"]))
    users = pd.Index(np.union1d(early["user_id"], later["user_id"]))
    del early, later

    behavior_items = train_items.get_indexer(behavior["video_id"]) + 1
    behavior = behavior.loc[behavior_items != 0]
    items = behavior_items[behavior_items != 0].astype(np.int32)
    times = behavior["time_ms"].to_numpy()
    users_of_behavior = behavior["user_id"].to_numpy()
    users_of_query = exposures["user_id"].to_numpy()
    query_times = exposures["time_ms"].to_numpy()
    starts = np.searchsorted(users_of_behavior, users_of_query).astype(np.int32)
    ends = starts.copy()
    for user, rows in exposures.groupby("user_id", sort=False).indices.items():
        first = starts[rows[0]]
        last = np.searchsorted(users_of_behavior, user, side="right")
        ends[rows] += np.searchsorted(times[first:last], query_times[rows], side="left")
    encoded_users = (users.get_indexer(users_of_query) + 1).astype(np.int32)
    encoded_items = (train_items.get_indexer(exposures["video_id"]) + 1).astype(np.int32)
    return (
        train_items, len(users) + 1, np.r_[items, np.int32(0)], np.r_[times, 0], starts, ends,
        encoded_users, encoded_items, query_times, exposures["date"].to_numpy(), exposures["is_click"].to_numpy(),
    )


@lru_cache(maxsize=1)
def _item_tags(folder, variant):
    raw_items = _behavior_log(folder, variant)[0]
    path = folder / get_feature_files(variant)["video_features_basic"]
    tags = pd.read_csv(path, usecols=["video_id", "tag"], dtype={"video_id": np.int32, "tag": "string"})
    primary = tags.set_index("video_id")["tag"].reindex(raw_items).str.split(",", n=1).str[0]
    codes, categories = pd.factorize(primary.mask(primary.eq("-1") | primary.eq("")))
    return np.r_[0, codes + 1].astype(np.int32), len(categories) + 1


def load_sequential_data(raw_root, variant, length, clicked_only=False, include_time=False):
    folder = Path(raw_root) / get_variant_dir(variant) / "data"
    (raw_items, user_vocab, items, times, starts, ends,
     users, targets, query_times, dates, clicks) = _behavior_log(folder, variant)
    vocab = {"user_id": user_vocab, "video_id": len(raw_items) + 1}
    eligible = np.ones(len(targets), dtype=bool)
    if clicked_only:
        eligible = (clicks == 1) & (targets != 0) & (ends > starts)
    if include_time:
        tag_by_item, vocab["tag"] = _item_tags(folder, variant)
        behavior_tags = tag_by_item[items]

    def split(rows):
        data = {
            "user_id": users[rows],
            "video_id": targets[rows],
            "is_click": clicks[rows],
            "history_items": HistoryWindow(items, starts[rows], ends[rows], length),
            "feature_vocab": vocab,
        }
        if include_time:
            data["tag"] = tag_by_item[targets[rows]]
            data["history_tags"] = HistoryWindow(behavior_tags, starts[rows], ends[rows], length)
            data["history_gaps"] = HistoryWindow(times, starts[rows], ends[rows], length, query_times[rows])
        return data

    return split(eligible & (dates < DEFAULT_TEST_DATE)), split(eligible & (dates == DEFAULT_TEST_DATE))
