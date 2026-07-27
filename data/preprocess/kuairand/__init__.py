"""
KuaiRand 预处理子包

暴露分阶段预处理 API，支持断点续跑和 27K 大数据集。
"""

from .raw_loader import (
    load_logs,
    load_trainval_logs,
    load_history_logs,
    load_user_features,
    load_video_features,
)
from .feature_engineer import (
    FeatureVocabulary,
    build_feature_vocabulary,
    encode_features,
    save_vocabulary,
    load_vocabulary,
    _safe_label_encode,
)
from .assembler import assemble, build_feature_dict_pkl
from .sequence_builder import build_click_history
from . import schema
import pandas as pd

# ═══════════════════════════════════════════════════════════════════════
# 内存优化工具
# ═══════════════════════════════════════════════════════════════════════


def _downcast_int(df: "pd.DataFrame") -> "pd.DataFrame":
    """将 int64 列降级为最小可行 int 类型，节省 ~50% 内存。"""
    import numpy as np
    for col in df.columns:
        if df[col].dtype == np.int64:
            c_min, c_max = df[col].min(), df[col].max()
            if c_min >= -128 and c_max <= 127:
                df[col] = df[col].astype(np.int8)
            elif c_min >= -32768 and c_max <= 32767:
                df[col] = df[col].astype(np.int16)
            elif c_min >= -2147483648 and c_max <= 2147483647:
                df[col] = df[col].astype(np.int32)
    return df


def _downcast_float(df: "pd.DataFrame") -> "pd.DataFrame":
    """将 float64 列降级为 float32，节省 50% 内存。"""
    import numpy as np
    for col in df.columns:
        if df[col].dtype == np.float64:
            df[col] = df[col].astype(np.float32)
    return df


# ═══════════════════════════════════════════════════════════════════════
# 流式编码 + 组装（Stage 3 + 4 融合）
# ═══════════════════════════════════════════════════════════════════════


def _pre_encode_user_features(
    user_df: "pd.DataFrame",
    vocab: "FeatureVocabulary",
) -> "pd.DataFrame":
    """预编码用户特征（in-place 修改 user_df，不复制）。"""
    import numpy as np

    le_user = vocab.label_encoders.get("user_id")
    if le_user is not None:
        user_df["user_id_encoded"] = _safe_label_encode(
            user_df["user_id"], le_user
        )
        user_df["user_id"] = user_df["user_id_encoded"]
        del user_df["user_id_encoded"]

    for feat in schema.USER_LABEL_ENCODE_FEATURES:
        le = vocab.label_encoders.get(feat)
        if le is not None and feat in user_df.columns:
            user_df[feat] = _safe_label_encode(user_df[feat].astype(str), le)

    onehot_cols = [c for c in user_df.columns if c.startswith("onehot_feat")]
    for feat in onehot_cols:
        if feat in vocab.sparse_vocabs:
            max_val = vocab.sparse_vocabs[feat] - 2
            user_df[feat] = user_df[feat].fillna(max_val + 1)
            user_df[feat] = user_df[feat].clip(0, max_val + 1).astype(int)

    return user_df


def _pre_encode_video_features(
    video_basic_df: "pd.DataFrame",
    vocab: "FeatureVocabulary",
) -> "pd.DataFrame":
    """预编码视频基础特征（in-place 修改，不复制 ~2.8GB 节省）。"""
    from .feature_engineer import _encode_tag

    le_video = vocab.label_encoders.get("video_id")
    if le_video is not None:
        video_basic_df["video_id_encoded"] = _safe_label_encode(
            video_basic_df["video_id"], le_video
        )

    for feat in schema.ITEM_LABEL_ENCODE_FEATURES:
        le = vocab.label_encoders.get(feat)
        if le is not None and feat in video_basic_df.columns:
            video_basic_df[feat] = _safe_label_encode(
                video_basic_df[feat].astype(str), le
            )

    if "tag" in video_basic_df.columns:
        video_basic_df["tag"] = video_basic_df["tag"].apply(
            lambda x: _encode_tag(x, vocab.tag_map)
        )
        video_basic_df["tag"] = video_basic_df["tag"].apply(
            lambda x: x[0] if isinstance(x, list) and len(x) > 0
            else schema.PAD_INDEX
        )

    return video_basic_df


def _merge_chunk_features(
    chunk: "pd.DataFrame",
    user_encoded: "pd.DataFrame",
    video_basic_encoded: "pd.DataFrame",
    video_stats_df: "pd.DataFrame",
    vocab: "FeatureVocabulary",
) -> "pd.DataFrame":
    """对单个 trainval 分块做特征合并编码。

    等价于原 encode_features 中合并 + NaN 填充 + tab 过滤部分。
    """
    import numpy as np
    import pandas as pd

    df = chunk.merge(user_encoded, on="user_id", how="left", suffixes=("", "_user"))
    df = df.merge(video_basic_encoded, on="video_id", how="left", suffixes=("", "_video"))
    df = df.merge(video_stats_df, on="video_id", how="left", suffixes=("", "_stats"))

    if "video_id_encoded" in df.columns:
        df["video_id"] = df["video_id_encoded"].fillna(schema.PAD_INDEX).astype(int)
        del df["video_id_encoded"]

    sparse_feat_cols = [
        c for c in vocab.sparse_vocabs.keys()
        if c in df.columns and c != "tag"
    ]
    for col in sparse_feat_cols:
        df[col] = df[col].fillna(schema.PAD_INDEX).astype(int)

    if "tag" in df.columns:
        df["tag"] = df["tag"].fillna(schema.PAD_INDEX).astype(int)

    for col in schema.ITEM_DENSE_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(schema.VIDEO_STATS_FILL_VALUE)

    if "tab" in df.columns:
        df = df[df["tab"].isin(schema.MAIN_TAB_SET)]

    return df


def _stream_assemble(
    trainval_log: "pd.DataFrame",
    user_df: "pd.DataFrame",
    video_basic_df: "pd.DataFrame",
    video_stats_df: "pd.DataFrame",
    history_log: "pd.DataFrame",
    vocab: "FeatureVocabulary",
    output_dir: "Path",
    chunk_size: int = 2_000_000,
) -> dict:
    """流式编码 + 序列构建 + 组装 —— 融合 Stage 3 + Stage 4。

    核心内存策略：trainval 分块处理，每块编码 → 计算序列 → 拆分 train/test
    → 写入临时数组，处理完即释放。NEVER 在内存中持有完整 encoded_trainval。

    峰值内存：单块(~0.6GB) + 共享特征(~9GB) + 累积 numpy array(~15GB) ≈ 25GB。
    """
    import gc
    import os
    import warnings
    import numpy as np
    import pandas as pd

    test_date = schema.DEFAULT_TEST_DATE
    hist_cols = ["user_id", "video_id", "date", "time_ms", "is_click"]

    # ── 确定输出列 ─────────────────────────────────────────────
    meta_exclude = {
        "date", "time_ms", "split_tag", "session_id",
        "date_parsed", "is_click_bool",
        "hourmin", "play_time_ms", "duration_ms",
        "profile_stay_time", "comment_stay_time", "is_rand",
    }

    # 用第一个小 chunk 确定输出 schema
    first_chunk = trainval_log.iloc[:min(1000, len(trainval_log))]
    first_encoded = _merge_chunk_features(
        first_chunk, user_df, video_basic_df, video_stats_df, vocab
    )
    output_cols = [
        c for c in first_encoded.columns
        if c not in meta_exclude
        and not any(c.endswith(s) for s in ("_user", "_video", "_stats"))
    ]
    del first_chunk, first_encoded

    # ── 预计算 train/test 行数 ─────────────────────────────────
    n_total = len(trainval_log)
    n_chunks = (n_total + chunk_size - 1) // chunk_size

    # train/test 计数从 date 列直接获取（无需编码）
    n_test = int((trainval_log["date"] == test_date).sum())
    n_train = n_total - n_test
    print(f"  Train: {n_train:,} | Test: {n_test:,} (test_date={test_date})")

    # ── 稠密特征精确分位数: np.memmap 全量收集 ────────────────
    # 算法: 单次遍历编码所有块 → 每个稠密特征值写入 memmap 临时文件
    # → 从 memmap 计算精确 qcut bin edges → 删临时文件。
    # 复杂度: O(N_chunks) 而非 O(N_features × N_chunks)。
    dense_bins = 10
    bin_edges = {}
    col_dtypes = {}
    dense_cols_in_data = []

    # 用一个小子集发现 dtype 和存在的稠密列
    print("  发现列 dtype 和稠密特征...")
    tiny_chunk = trainval_log.iloc[:min(5000, n_total)]
    tiny_encoded = _merge_chunk_features(
        tiny_chunk, user_df, video_basic_df, video_stats_df, vocab
    )
    col_dtypes = {
        col: tiny_encoded[col].dtype
        for col in output_cols
        if col in tiny_encoded.columns
    }
    dense_cols_in_data = [
        c for c in schema.ITEM_DENSE_FEATURES
        if c in tiny_encoded.columns
    ]
    del tiny_chunk, tiny_encoded
    gc.collect()
    print(f"    {len(col_dtypes)} 列, {len(dense_cols_in_data)} 个稠密特征")

    if dense_bins > 0 and dense_cols_in_data:
        import tempfile
        tmpdir = tempfile.mkdtemp(prefix="kuairand_dense_")

        # 创建 memmap 文件（每特征一个，存全量 float32 值）
        dense_mmaps = {}
        for feat in dense_cols_in_data:
            fpath = os.path.join(tmpdir, f"{feat}.dat")
            dense_mmaps[feat] = np.memmap(
                fpath, dtype=np.float32, mode="w+", shape=(n_total,)
            )

        # 单次遍历: 编码所有块 → 填充 memmap
        print(f"  [Pass 1/2] 编码全量数据 → 收集稠密特征值 "
              f"({n_chunks} 块, 块大小 {chunk_size:,})...")
        offset = 0
        for i in range(n_chunks):
            start = i * chunk_size
            end = min(start + chunk_size, n_total)
            chunk = trainval_log.iloc[start:end]
            encoded = _merge_chunk_features(
                chunk, user_df, video_basic_df, video_stats_df, vocab
            )
            n = len(encoded)
            for feat in dense_cols_in_data:
                vals = encoded[feat].fillna(np.nan).values.astype(np.float32)
                dense_mmaps[feat][offset:offset + n] = vals
            offset += n
            del chunk, encoded
            gc.collect()
            if (i + 1) % 10 == 0 or i == n_chunks - 1:
                print(f"    已收集 {end:,}/{n_total:,} 行 "
                      f"({end / n_total * 100:.0f}%)", flush=True)

        # 从 memmap 逐特征计算精确分位数，算完即删
        print(f"  计算 {len(dense_cols_in_data)} 个稠密特征的精确分位数...")
        for fi, feat in enumerate(dense_cols_in_data):
            dense_mmaps[feat].flush()
            all_vals = dense_mmaps[feat]
            valid = all_vals[~np.isnan(all_vals)]
            if len(valid) >= dense_bins:
                try:
                    _, edges = pd.qcut(
                        valid, q=dense_bins, retbins=True,
                        duplicates="drop",
                    )
                    bin_edges[feat] = edges
                except Exception:
                    pass
            del valid
            # 立即释放 memmap + 删临时文件
            del dense_mmaps[feat]
            fpath = os.path.join(tmpdir, f"{feat}.dat")
            if os.path.exists(fpath):
                os.remove(fpath)
            if (fi + 1) % 15 == 0:
                print(f"    分位数: {fi + 1}/{len(dense_cols_in_data)}",
                      flush=True)

        print(f"    完成: {len(bin_edges)} 个特征的分位数")
        os.rmdir(tmpdir)

    # ── 预分配输出数组（np.memmap: 磁盘-backed，OS 自由换页）──
    print("  预分配输出数组 (memmap 磁盘-backed)...")
    import tempfile as _tmpmod
    _out_tmpdir = _tmpmod.mkdtemp(prefix="kuairand_out_")
    train_arrays = {}
    test_arrays = {}
    for col in output_cols:
        dt = col_dtypes.get(col, np.dtype("int64"))
        if col == "last_k_clicked_items":
            # 序列特征 object dtype — 不支持 memmap，用 np.empty
            train_arrays[col] = np.empty(n_train, dtype=object)
            test_arrays[col] = np.empty(n_test, dtype=object)
        elif col == "session_id":
            train_arrays[col] = np.empty(n_train, dtype=object)
            test_arrays[col] = np.empty(n_test, dtype=object)
        elif dt == np.dtype("float64") or dt == np.dtype("float32"):
            train_arrays[col] = np.memmap(
                os.path.join(_out_tmpdir, f"train_{col}.dat"),
                dtype=np.float32, mode="w+", shape=(n_train,)
            )
            test_arrays[col] = np.memmap(
                os.path.join(_out_tmpdir, f"test_{col}.dat"),
                dtype=np.float32, mode="w+", shape=(n_test,)
            )
        else:
            train_arrays[col] = np.memmap(
                os.path.join(_out_tmpdir, f"train_{col}.dat"),
                dtype=np.int32, mode="w+", shape=(n_train,)
            )
            test_arrays[col] = np.memmap(
                os.path.join(_out_tmpdir, f"test_{col}.dat"),
                dtype=np.int32, mode="w+", shape=(n_test,)
            )

    # ── 构建 history 端点: 编码 + 计算每用户最新累积点击 ──────
    print("  预处理 history 序列数据...")
    le_user = vocab.label_encoders.get("user_id")
    le_video = vocab.label_encoders.get("video_id")
    if le_user is not None:
        history_log["user_id"] = _safe_label_encode(
            history_log["user_id"], le_user
        ).astype(int)
    if le_video is not None:
        history_log["video_id"] = _safe_label_encode(
            history_log["video_id"], le_video
        ).astype(int)

    # 从 history_log 计算每个用户在 history 期间累积的点击
    # 按 (user_id, date) 聚合，维护日期顺序
    hist_clicked = history_log[history_log["is_click"] == 1]
    user_cum_hist: dict = {}
    if len(hist_clicked) > 0:
        hist_sorted = hist_clicked.sort_values(by=["user_id", "date", "time_ms"])
        for (uid, d), grp in hist_sorted.groupby(["user_id", "date"], sort=False):
            clicks = grp["video_id"].tolist()
            cur = user_cum_hist.get(uid, [])
            cur.extend(clicks)
            user_cum_hist[uid] = cur

    del history_log, hist_clicked
    gc.collect()

    # ── 分块编码 + 序列构建 + 组装 ─────────────────────────────
    print(f"  流式处理 {n_chunks} 个块 (块大小 {chunk_size:,})...")
    train_pos = 0
    test_pos = 0
    # 跟踪 trainval 部分新增的累积点击（块间连续性）
    trainval_cum_hist: dict = {}

    for i in range(n_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, n_total)
        chunk = trainval_log.iloc[start:end]

        # ── 编码 ──────────────────────────────────────────────
        encoded = _merge_chunk_features(
            chunk, user_df, video_basic_df, video_stats_df, vocab
        )
        del chunk

        # 稠密特征分桶
        for feat, edges in bin_edges.items():
            if feat in encoded.columns:
                binned = pd.cut(
                    encoded[feat], bins=edges, labels=False, include_lowest=True
                )
                encoded[feat] = np.where(
                    binned >= 0, binned.astype(int) + 1, schema.PAD_INDEX
                )

        # ── click_history: 向量化 groupby 按天计算 ─────────────
        encoded = encoded.sort_values(
            by=["user_id", "date", "time_ms"]
        ).reset_index(drop=True)

        hist_column = np.full(
            (len(encoded), schema.DEFAULT_HISTORY_K),
            schema.PAD_INDEX, dtype=np.int64,
        )

        # 按 (user_id, date) 聚合：同一天的所有行获得相同的历史
        for (uid, d), grp in encoded.groupby(["user_id", "date"], sort=False):
            row_idxs = grp.index.values  # row positions in encoded
            # 当前用户的累积历史 (history + 之前 trainval 块的点击)
            cur_hist = (
                user_cum_hist.get(uid, [])
                + trainval_cum_hist.get(uid, [])
            )
            if len(cur_hist) > schema.DEFAULT_HISTORY_K:
                cur_hist = cur_hist[-schema.DEFAULT_HISTORY_K:]
            hist_arr = np.array(cur_hist, dtype=np.int64)
            if len(hist_arr) < schema.DEFAULT_HISTORY_K:
                hist_arr = np.pad(
                    hist_arr,
                    (schema.DEFAULT_HISTORY_K - len(hist_arr), 0),
                    constant_values=schema.PAD_INDEX,
                )
            hist_column[row_idxs] = hist_arr

            # 收集今天的点击，加入累积历史供后续日期使用
            today_clicked = grp[grp["is_click"] == 1]
            if len(today_clicked) > 0:
                new_clicks = today_clicked["video_id"].tolist()
                tv_hist = trainval_cum_hist.get(uid, [])
                tv_hist.extend(new_clicks)
                trainval_cum_hist[uid] = tv_hist

        # 合并产生的 DataFrame 碎片化是 merge 的副作用，不影响正确性
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="DataFrame is highly fragmented"
            )
            encoded["last_k_clicked_items"] = list(hist_column)

        # ── 会话 ID ─────────────────────────────────────────
        from .sequence_builder import build_session_ids
        encoded["session_id"] = build_session_ids(
            encoded[["user_id", "time_ms"]]
        )

        # ── 拆分 train/test ─────────────────────────────────
        test_mask = encoded["date"] == test_date
        train_rows = encoded[~test_mask]
        test_rows = encoded[test_mask]
        n_tr = len(train_rows)
        n_te = len(test_rows)

        # ── 写入输出数组 ────────────────────────────────────
        for col in output_cols:
            if col not in encoded.columns:
                continue
            if col == "last_k_clicked_items":
                train_arrays[col][train_pos:train_pos + n_tr] = (
                    train_rows[col].values
                )
                test_arrays[col][test_pos:test_pos + n_te] = (
                    test_rows[col].values
                )
            elif col == "session_id":
                train_arrays[col][train_pos:train_pos + n_tr] = (
                    train_rows[col].values.astype(str)
                )
                test_arrays[col][test_pos:test_pos + n_te] = (
                    test_rows[col].values.astype(str)
                )
            else:
                try:
                    train_arrays[col][train_pos:train_pos + n_tr] = (
                        train_rows[col].values.astype(train_arrays[col].dtype)
                    )
                    test_arrays[col][test_pos:test_pos + n_te] = (
                        test_rows[col].values.astype(test_arrays[col].dtype)
                    )
                except (ValueError, TypeError):
                    train_arrays[col][train_pos:train_pos + n_tr] = (
                        train_rows[col].values
                    )
                    test_arrays[col][test_pos:test_pos + n_te] = (
                        test_rows[col].values
                    )

        train_pos += n_tr
        test_pos += n_te

        del encoded, train_rows, test_rows
        gc.collect()

        if (i + 1) % 10 == 0 or i == n_chunks - 1:
            print(f"  已处理 {end:,}/{n_total:,} 行 ({end/n_total*100:.0f}%)",
                  flush=True)

    # ── 保存（protocol=5 对 memmap 使用零拷贝）────────────────
    print("  保存到 pickle (protocol=5, memmap 零拷贝)...")
    import pickle as pkl
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "kuairand_train_eval.pkl"
    data_dict = {"train": train_arrays, "test": test_arrays}
    with open(output_path, "wb") as f:
        pkl.dump(data_dict, f, protocol=5)
    size_mb = output_path.stat().st_size / 1e6
    print(f"  数据已保存: {output_path} ({size_mb:.0f} MB)")

    # 清理 memmap 临时文件
    import shutil
    shutil.rmtree(_out_tmpdir, ignore_errors=True)

    return data_dict


# ═══════════════════════════════════════════════════════════════════════
# 主入口: preprocess
# ═══════════════════════════════════════════════════════════════════════


def preprocess(input_path, output_path, variant: str = "1K"):
    """预处理 KuaiRand 数据（分阶段 + checkpoint + 流式内存优化）。

    断点续跑:
    - 若 vocab 文件已存在 → 跳过 Stage 2，直接加载
    - 若最终 train_eval.pkl 已存在 → 跳过全部，直接返回
    - 其它阶段无法跳过（Stage 1 加载数据、Stage 3+4 为流式管道）

    内存策略:
    - dtype 降级: int64→int32/int16, float64→float32
    - 特征预编码: 原地编码，避免 copy
    - 流式管道: Stage 3+4 融合为分块处理，单块峰值 ~0.6GB

    Args:
        input_path: 原始数据目录。
        output_path: 处理后数据的输出目录。
        variant: 数据集变体，``"1K"`` 或 ``"27K"``。
    """
    from pathlib import Path
    import gc
    import pickle as pkl
    import numpy as np
    import pandas as pd

    print("=" * 60)
    print(f"KuaiRand 数据预处理 (变体: {variant})")
    print("=" * 60)

    # ── 检查断点状态 ──────────────────────────────────────────
    vocab_path = output_path / "feature_dict" / "kuairand_vocabulary.pkl"
    feature_dict_path = output_path / "feature_dict" / "kuairand_feature_dict.pkl"
    final_path = output_path / "train_eval_sample_final" / "kuairand_train_eval.pkl"
    cache_dir = output_path / "_cache"

    vocab_exists = vocab_path.exists() and feature_dict_path.exists()
    final_exists = final_path.exists()
    cache_exists = (cache_dir / "trainval_log.pkl").exists()

    # 打印断点状态
    print("\n断点检查:")
    print(f"  {'✓' if final_exists else '✗'} 最终输出 (train_eval.pkl)")
    print(f"  {'✓' if vocab_exists else '✗'} 特征词典 (vocab.pkl)")
    print(f"  {'✓' if cache_exists else '✗'} Stage 1 数据缓存")
    print()

    if final_exists:
        print("  → 最终输出已存在，跳过全部预处理。")
        with open(final_path, "rb") as f:
            return pkl.load(f)

    if vocab_exists:
        print("  → Stage 2 将跳过（vocab 已存在），加载缓存。")
    if cache_exists:
        print("  → Stage 1 将从缓存加载（比 CSV 快 ~5-10×）。")
    else:
        print("  → Stage 1 将从 CSV 加载（首次运行，下次将从缓存加载）。")
    print()

    # ── Stage 1: 加载数据（从缓存或 CSV）─────────────────────
    if cache_exists:
        print("[Stage 1/4] 从缓存加载数据...")
        trainval_log = pd.read_pickle(cache_dir / "trainval_log.pkl")
        user_df = pd.read_pickle(cache_dir / "user_df.pkl")
        video_basic_df = pd.read_pickle(cache_dir / "video_basic_df.pkl")
        video_stats_df = pd.read_pickle(cache_dir / "video_stats_df.pkl")
        print(f"  trainval: {len(trainval_log):,} 行 × {len(trainval_log.columns)} 列")
        print(f"  user:     {len(user_df):,} 行")
        print(f"  video:    {len(video_basic_df):,} / {len(video_stats_df):,} 行")
    else:
        print("[Stage 1/4] 从 CSV 加载原始数据...")
        trainval_log = load_trainval_logs(input_path, variant=variant)
        user_df = load_user_features(input_path, variant=variant)
        video_basic_df, video_stats_df = load_video_features(input_path, variant=variant)

        # dtype 降级
        print("  降级 dtype (int64→int32, float64→float32)...")
        trainval_log = _downcast_int(trainval_log)
        video_basic_df = _downcast_int(video_basic_df)
        video_stats_df = _downcast_float(video_stats_df)
        video_stats_df = _downcast_int(video_stats_df)

        # 保存缓存供后续运行使用
        print("  保存 Stage 1 缓存...")
        cache_dir.mkdir(parents=True, exist_ok=True)
        trainval_log.to_pickle(cache_dir / "trainval_log.pkl")
        user_df.to_pickle(cache_dir / "user_df.pkl")
        video_basic_df.to_pickle(cache_dir / "video_basic_df.pkl")
        video_stats_df.to_pickle(cache_dir / "video_stats_df.pkl")

    # ── Stage 2: 构建或加载特征词典 ───────────────────────────
    if vocab_exists:
        print(f"\n[Stage 2/4] ⏭ 跳过（vocab 已存在）→ 从磁盘加载")
        vocab = load_vocabulary(vocab_path)
    else:
        print("\n[Stage 2/4] 构建特征词典（仅使用 trainval 数据）...")
        vocab = build_feature_vocabulary(
            user_df, video_basic_df, video_stats_df, trainval_log
        )
        vocab_path.parent.mkdir(parents=True, exist_ok=True)
        save_vocabulary(vocab, vocab_path)
        build_feature_dict_pkl(vocab, feature_dict_path)

    # ── Stage 3+4: 流式编码 + 序列构建 + 组装 ─────────────────
    print("\n[Stage 3+4/4] 预编码特征 → 流式编码 + 序列 + 组装...")

    # 预编码特征（in-place，只做一次）
    print("  预编码用户特征...")
    user_df = _pre_encode_user_features(user_df, vocab)
    print("  预编码视频特征...")
    video_basic_df = _pre_encode_video_features(video_basic_df, vocab)

    # 加载 history 日志（仅序列构建需要的 5 列）
    print("  加载 history 日志...")
    history_log = load_history_logs(input_path, variant=variant)
    history_log = _downcast_int(history_log)

    # 流式管道：分块编码 + 组装
    data_dict = _stream_assemble(
        trainval_log=trainval_log,
        user_df=user_df,
        video_basic_df=video_basic_df,
        video_stats_df=video_stats_df,
        history_log=history_log,
        vocab=vocab,
        output_dir=output_path / "train_eval_sample_final",
    )

    print("\n" + "=" * 60)
    print("预处理完成！")
    train_n = len(data_dict.get("train", {}).get("is_click", []))
    test_n = len(data_dict.get("test", {}).get("is_click", []))
    print(f"  Train 样本: {train_n:,}")
    print(f"  Test 样本:  {test_n:,}")
    print("=" * 60)

    return data_dict


__all__ = [
    "load_logs",
    "load_trainval_logs",
    "load_history_logs",
    "load_user_features",
    "load_video_features",
    "FeatureVocabulary",
    "build_feature_vocabulary",
    "encode_features",
    "save_vocabulary",
    "load_vocabulary",
    "assemble",
    "build_feature_dict_pkl",
    "build_click_history",
    "preprocess",
    "schema",
]
