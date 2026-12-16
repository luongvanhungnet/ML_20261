"""Rebuild Chapter 1 UNSW-NB15 tables and figures from the repository CSVs.

Run from the repository root:
    python report/scripts/generate_dataset_figures.py

All descriptive analysis is fitted or summarized on the official training
partition. The official test partition is used only for its class counts,
quality audit, category-vocabulary comparison, and train/test comparisons.
No model is trained by this script.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "UNSW_NB15"
OUT = ROOT / "report"
FIG = OUT / "figures" / "dataset"
ART = OUT / "artifacts"
SEED = 42
TARGET = "attack_cat"
DROP = ["id", "label"]
CATEGORICAL = ["proto", "service", "state"]
TTL = ["sttl", "dttl", "ct_state_ttl"]
LABEL_ORDER = [
    "Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance",
    "Analysis", "Backdoor", "Shellcode", "Worms",
]
COLORS = {"train": "#2674b8", "test": "#e07a32", "blue": "#2674b8", "orange": "#e07a32"}


def read_partition(filename: str) -> pd.DataFrame:
    frame = pd.read_csv(DATA / filename, encoding="utf-8-sig", low_memory=False)
    frame.columns = frame.columns.str.strip()
    frame[TARGET] = frame[TARGET].astype("string").str.strip().replace({"Backdoors": "Backdoor"})
    return frame


def savefig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", metadata={"Creator": "generate_dataset_figures.py"})
    plt.close(fig)


def quality_row(frame: pd.DataFrame, name: str, features: list[str]) -> dict:
    numeric = frame[features].select_dtypes(include=np.number)
    feat_hash = pd.util.hash_pandas_object(frame[features], index=False)
    full_hash = pd.util.hash_pandas_object(frame[features + [TARGET]], index=False)
    label_n = pd.DataFrame({"feature_hash": feat_hash.to_numpy(), "label": frame[TARGET].to_numpy()})
    conflict_hash = set(label_n.groupby("feature_hash", sort=False)["label"].nunique().loc[lambda s: s > 1].index)
    conflict_rows = feat_hash.isin(conflict_hash)
    return {
        "partition": name,
        "rows": len(frame),
        "columns_raw": frame.shape[1],
        "missing_cells": int(frame.isna().sum().sum()),
        "infinite_numeric_cells": int(np.isinf(numeric.to_numpy(dtype=float)).sum()),
        "duplicate_feature_label_rows": int(full_hash.duplicated().sum()),
        "duplicate_feature_vector_rows": int(feat_hash.duplicated().sum()),
        "conflicting_feature_vectors": len(conflict_hash),
        "rows_in_conflicting_feature_vectors": int(conflict_rows.sum()),
        "constant_numeric_features": int((numeric.nunique(dropna=False) <= 1).sum()),
    }


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": "#454b52",
        "xtick.color": "#454b52",
        "ytick.color": "#454b52",
        "grid.color": "#dce2e8",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # The file names in this local copy are reversed relative to official sizes.
    a = read_partition("UNSW_NB15_training-set.csv")
    b = read_partition("UNSW_NB15_testing-set.csv")
    if len(a) > len(b):
        train, test = a, b
        train_file, test_file = "UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"
    else:
        train, test = b, a
        train_file, test_file = "UNSW_NB15_testing-set.csv", "UNSW_NB15_training-set.csv"
    features = [c for c in train.columns if c not in DROP + [TARGET]]
    numeric = train[features].select_dtypes(include=np.number).columns.tolist()

    # Dataset inventory and class distribution.
    class_rows = []
    for label in LABEL_ORDER:
        n_train = int((train[TARGET] == label).sum())
        n_test = int((test[TARGET] == label).sum())
        class_rows.append({
            "class": label,
            "train_count": n_train,
            "train_share_pct": n_train / len(train) * 100,
            "test_count": n_test,
            "test_share_pct": n_test / len(test) * 100,
        })
    class_dist = pd.DataFrame(class_rows)
    class_dist.to_csv(ART / "class_distribution.csv", index=False, encoding="utf-8-sig")

    class_counts = train[TARGET].value_counts()
    inventory = [
        ("train_rows", len(train), f"Từ {train_file}; chọn theo số dòng"),
        ("test_rows", len(test), f"Từ {test_file}; chọn theo số dòng"),
        ("total_rows", len(train) + len(test), "Tổng hai partition"),
        ("columns_raw", train.shape[1], "Cột trước khi tách nhãn"),
        ("input_features_raw", len(features), "Sau khi bỏ id, label và attack_cat khỏi đầu vào"),
        ("numeric_input_features", len(numeric), "Trong 42 đầu vào"),
        ("categorical_input_features", len(CATEGORICAL), "proto, service, state"),
        ("target_classes", train[TARGET].nunique(), "attack_cat sau chuẩn hóa Backdoors -> Backdoor"),
        ("train_largest_class", class_counts.idxmax(), "Lớp đông nhất trong training"),
        ("train_largest_class_rows", int(class_counts.max()), "Số dòng training"),
        ("train_smallest_class", class_counts.idxmin(), "Lớp ít nhất trong training"),
        ("train_smallest_class_rows", int(class_counts.min()), "Số dòng training"),
        ("imbalance_ratio_train", class_counts.max() / class_counts.min(), "Lớp đông nhất / lớp ít nhất"),
        ("seed", SEED, "Dùng cho lấy mẫu trong EDA và pipeline checkpoint 2"),
    ]
    pd.DataFrame(inventory, columns=["statistic", "value", "note"]).to_csv(
        ART / "dataset_statistics.csv", index=False, encoding="utf-8-sig"
    )

    # Quality audit. Duplicate counts are kept distinct by definition.
    quality = pd.DataFrame([
        quality_row(train, "train", features),
        quality_row(test, "test", features),
    ])
    quality.to_csv(ART / "data_quality_summary.csv", index=False, encoding="utf-8-sig")
    tr_feature_hash = pd.util.hash_pandas_object(train[features], index=False)
    te_feature_hash = pd.util.hash_pandas_object(test[features], index=False)
    tr_full_hash = pd.util.hash_pandas_object(train[features + [TARGET]], index=False)
    te_full_hash = pd.util.hash_pandas_object(test[features + [TARGET]], index=False)
    tr_full_set = set(tr_full_hash)
    tr_feature_set = set(tr_feature_hash)
    overlap = pd.DataFrame([{
        "test_rows_identical_feature_and_label_seen_in_train": int(te_full_hash.isin(tr_full_set).sum()),
        "test_rows_feature_vector_seen_in_train": int(te_feature_hash.isin(tr_feature_set).sum()),
        "test_rows_feature_seen_but_label_differs": int((te_feature_hash.isin(tr_feature_set) & ~te_full_hash.isin(tr_full_set)).sum()),
        "unique_feature_label_records_shared": len(set(te_full_hash) & tr_full_set),
    }])
    overlap.to_csv(ART / "train_test_overlap.csv", index=False, encoding="utf-8-sig")

    # Numerical summaries, with IQR fences included only as descriptive outlier flags.
    numeric_summary = train[numeric].describe(percentiles=[.25, .5, .75]).T
    numeric_summary["skewness"] = train[numeric].skew()
    numeric_summary["missing"] = train[numeric].isna().sum()
    numeric_summary["infinite"] = np.isinf(train[numeric].to_numpy(dtype=float)).sum(axis=0)
    numeric_summary.index.name = "feature"
    numeric_summary.reset_index().to_csv(ART / "numeric_summary.csv", index=False, encoding="utf-8-sig")
    modal_rows = []
    for col in numeric:
        modal = train[col].value_counts(dropna=False)
        modal_rows.append({
            "feature": col,
            "unique_values": int(train[col].nunique(dropna=False)),
            "modal_value": modal.index[0],
            "modal_count": int(modal.iloc[0]),
            "modal_share_pct": float(modal.iloc[0] / len(train) * 100),
            "variance": float(train[col].var()),
        })
    pd.DataFrame(modal_rows).sort_values("modal_share_pct", ascending=False).to_csv(
        ART / "numeric_modal_concentration.csv", index=False, encoding="utf-8-sig"
    )
    outlier_rows = []
    for col in numeric:
        q1, q3 = train[col].quantile([.25, .75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        outlier_rows.append({
            "feature": col,
            "iqr_lower_fence": low,
            "iqr_upper_fence": high,
            "rows_outside_fences": int(((train[col] < low) | (train[col] > high)).sum()),
            "percent_outside_fences": float(((train[col] < low) | (train[col] > high)).mean() * 100),
            "note": "Mốc mô tả Tukey, không phải quy tắc lọc trong pipeline",
        })
    pd.DataFrame(outlier_rows).to_csv(ART / "iqr_outlier_summary.csv", index=False, encoding="utf-8-sig")

    # Categorical frequency and unseen values.
    vocab = {c: set(train[c].dropna().astype(str)) for c in CATEGORICAL}
    cat_rows = []
    unseen_rows = []
    for col in CATEGORICAL:
        counts = train[col].value_counts(dropna=False)
        for value, count in counts.items():
            cat_rows.append({"feature": col, "category": str(value), "train_count": int(count),
                             "train_share_pct": count / len(train) * 100})
        test_vals = test[col].astype(str)
        unseen = sorted(set(test_vals) - vocab[col])
        unseen_rows.append({
            "feature": col,
            "train_unique_values": len(vocab[col]),
            "test_unique_values": test[col].nunique(dropna=False),
            "unseen_test_categories": " | ".join(unseen),
            "unseen_test_category_count": len(unseen),
            "test_rows_with_unseen_category": int((~test_vals.isin(vocab[col])).sum()),
        })
    pd.DataFrame(cat_rows).to_csv(ART / "categorical_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(unseen_rows).to_csv(ART / "unseen_test_categories.csv", index=False, encoding="utf-8-sig")

    # Correlation pairs and feature-target mutual information from the existing notebook protocol.
    corr = train[numeric].corr(method="pearson")
    corr.rename_axis("feature").to_csv(ART / "numeric_correlation.csv", encoding="utf-8-sig")
    pairs = corr.where(np.tril(np.ones(corr.shape), k=-1).astype(bool)).stack().rename("pearson_r").reset_index()
    pairs.columns = ["feature_a", "feature_b", "pearson_r"]
    pairs.loc[pairs["pearson_r"].abs() >= .95].sort_values("pearson_r", key=abs, ascending=False).to_csv(
        ART / "high_correlation_pairs.csv", index=False, encoding="utf-8-sig"
    )
    mi_sample = pd.concat([
        g.sample(int(20_000 * len(g) / len(train)) + 1, random_state=SEED)
        for _, g in train.groupby(TARGET)
    ]).reset_index(drop=True)
    mi_x = mi_sample[features].copy()
    for col in CATEGORICAL:
        mi_x[col] = mi_x[col].astype("category").cat.codes
    is_discrete = [col in CATEGORICAL for col in features]
    mi_values = mutual_info_classif(mi_x, mi_sample[TARGET], discrete_features=is_discrete, random_state=SEED)
    mi = pd.DataFrame({"feature": features, "mutual_information_nats": mi_values}).sort_values(
        "mutual_information_nats", ascending=False
    )
    mi.to_csv(ART / "mutual_information.csv", index=False, encoding="utf-8-sig")

    # Figure 1: imbalance and train/test composition shift.
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.6, 6.0), gridspec_kw={"width_ratios": [1.05, 1]})
    y = np.arange(len(class_dist))
    h = .36
    ax0.barh(y - h / 2, class_dist["train_count"], height=h, label="Huấn luyện", color=COLORS["train"])
    ax0.barh(y + h / 2, class_dist["test_count"], height=h, label="Kiểm tra", color=COLORS["test"])
    ax0.set_xscale("log")
    ax0.invert_yaxis()
    ax0.set_yticks(y, class_dist["class"])
    ax0.set_xlabel("Số bản ghi (thang logarit)")
    ax0.set_title("Số lượng theo lớp")
    ax0.legend(loc="lower right")
    ax0.grid(axis="y", visible=False)
    ax1.barh(y - h / 2, class_dist["train_share_pct"], height=h, label="Huấn luyện", color=COLORS["train"])
    ax1.barh(y + h / 2, class_dist["test_share_pct"], height=h, label="Kiểm tra", color=COLORS["test"])
    ax1.invert_yaxis()
    ax1.set_yticks(y, class_dist["class"])
    ax1.set_xlabel("Tỷ trọng trong partition (%)")
    ax1.set_title("Tỷ trọng lớp")
    ax1.grid(axis="y", visible=False)
    fig.suptitle("Phân bố lớp và khác biệt giữa hai partition", x=.02, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "class_distribution")

    # Figure 2: row-id shortcut diagnostic, sampled only for legibility.
    order = train.groupby(TARGET)["id"].median().sort_values().index.tolist()
    id_sample = train.sample(20_000, random_state=SEED)
    fig, ax = plt.subplots(figsize=(10.8, 4.6))
    sns.stripplot(data=id_sample, x="id", y=TARGET, order=order, color=COLORS["blue"],
                  size=1.5, alpha=.42, jitter=.28, ax=ax)
    ax.set_title("Nhãn theo id bản ghi: dữ liệu được lưu theo các khối")
    ax.set_xlabel("id (thứ tự dòng trong partition training)")
    ax.set_ylabel("")
    ax.ticklabel_format(style="plain", axis="x")
    fig.tight_layout()
    savefig(fig, "id_label_leakage")

    # Figure 3: raw scale and log1p for visualization only.
    show = ["sbytes", "dbytes", "dur", "rate"]
    fig, axes = plt.subplots(2, 4, figsize=(12.8, 6.3))
    for j, col in enumerate(show):
        axes[0, j].hist(train[col], bins=60, color=COLORS["blue"], edgecolor="white", linewidth=.25)
        axes[0, j].set_title(f"{col} — gốc", fontsize=10)
        axes[1, j].hist(np.log1p(train[col]), bins=60, color=COLORS["blue"], edgecolor="white", linewidth=.25)
        axes[1, j].set_title(f"log1p({col})", fontsize=10)
        axes[0, j].set_ylabel("Số bản ghi")
        axes[1, j].set_ylabel("Số bản ghi")
        axes[0, j].set_xlabel(col)
        axes[1, j].set_xlabel("log1p giá trị")
    fig.suptitle("Độ lệch của một số đặc trưng số trong training", x=.02, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "numeric_skew_log_view")

    # Figure 4: categorical counts and fingerprints by attack category.
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15.0, 5.7), gridspec_kw={"width_ratios": [1.1, 1, .9]})
    top_proto = train["proto"].value_counts().head(8).sort_values()
    ax0.barh(top_proto.index.astype(str), top_proto.values, color=COLORS["blue"])
    ax0.set_title("8 proto phổ biến nhất")
    ax0.set_xlabel("Số bản ghi")
    ax0.set_ylabel("proto")
    for ax, col in ((ax1, "service"), (ax2, "state")):
        share = pd.crosstab(train[TARGET], train[col], normalize="index").reindex(LABEL_ORDER).fillna(0) * 100
        share = share.loc[:, share.sum().sort_values(ascending=False).index]
        if col == "service":
            share = share.rename(columns={"-": "— (không rõ)"})
        sns.heatmap(share, cmap="Blues", vmin=0, vmax=100, linewidths=.35, linecolor="white",
                    cbar_kws={"label": "% trong lớp", "shrink": .7}, ax=ax)
        ax.set_title(f"Tỷ trọng {col} theo lớp")
        ax.set_xlabel(col)
        ax.set_ylabel("Lớp attack_cat" if col == "service" else "")
        ax.tick_params(axis="x", labelrotation=60)
        ax.tick_params(axis="y", labelrotation=0)
    fig.suptitle("Ba đặc trưng phân loại của dữ liệu training", x=.02, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "categorical_fingerprints")

    # Figure 5: TTL feature shortcut, per class, on a log axis for display.
    order = LABEL_ORDER
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6))
    for ax, col in zip(axes, ["sttl", "ct_state_ttl"]):
        plotted = train[[TARGET, col]].copy()
        plotted[col] = np.log1p(plotted[col])
        sns.boxplot(data=plotted, x=col, y=TARGET, order=order, color="#78a9d5", linewidth=.7,
                    fliersize=.35, whis=1.5, ax=ax)
        ax.set_title(f"log1p({col}) theo lớp")
        ax.set_xlabel(f"log1p({col})")
        ax.set_ylabel("")
    fig.suptitle("TTL và trạng thái kết nối: tín hiệu dễ học gắn với testbed", x=.02, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "ttl_shortcut")

    # Figure 6: all numerical features, train-only Pearson correlations.
    fig, ax = plt.subplots(figsize=(12.0, 10.4))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                linewidths=.15, linecolor="white", square=True,
                cbar_kws={"label": "Hệ số tương quan Pearson", "shrink": .75}, ax=ax)
    ax.set_title("Tương quan Pearson giữa 39 đặc trưng số (training)", pad=14)
    ax.tick_params(axis="x", labelrotation=70, labelsize=7)
    ax.tick_params(axis="y", labelrotation=0, labelsize=7)
    fig.tight_layout()
    savefig(fig, "numeric_correlation")

    # Figure 7: existing notebook's stratified-sample mutual information analysis.
    top20 = mi.head(20).sort_values("mutual_information_nats")
    fig, ax = plt.subplots(figsize=(9.0, 6.7))
    ax.barh(top20["feature"], top20["mutual_information_nats"], color=COLORS["blue"], height=.68)
    ax.set_xlabel("Mutual information với attack_cat (nat)")
    ax.set_title("20 đặc trưng có MI cao nhất trên mẫu phân tầng training")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    savefig(fig, "mutual_information_top20")

    # Figure 8: PCA projection from training only; log1p/scaler are for display.
    pca_sample = pd.concat([
        g.sample(min(len(g), 1_000), random_state=SEED)
        for _, g in train.groupby(TARGET)
    ]).reset_index(drop=True)
    z = StandardScaler().fit_transform(np.log1p(pca_sample[numeric]))
    pca = PCA(n_components=2, random_state=SEED)
    projection = pca.fit_transform(z)
    pca_stats = pd.DataFrame([{
        "sample_rows": len(pca_sample),
        "pc1_variance_share": pca.explained_variance_ratio_[0],
        "pc2_variance_share": pca.explained_variance_ratio_[1],
        "pc1_pc2_total_variance_share": pca.explained_variance_ratio_.sum(),
        "note": "EDA visualization on train only; log1p + StandardScaler are not checkpoint-2 model preprocessing",
    }])
    pca_stats.to_csv(ART / "pca_summary.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    palette = dict(zip(LABEL_ORDER, sns.color_palette("tab10", n_colors=len(LABEL_ORDER))))
    for label in LABEL_ORDER:
        m = pca_sample[TARGET].to_numpy() == label
        ax.scatter(projection[m, 0], projection[m, 1], s=9, alpha=.53 if label == "Normal" else .68,
                   label=label, color=palette[label], linewidths=0, rasterized=True)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% phương sai)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% phương sai)")
    ax.set_title("PCA trên đặc trưng số: một hình chiếu mô tả, không phải bộ phân lớp")
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1.0), title="Lớp")
    fig.tight_layout()
    savefig(fig, "pca_train_projection")

    # Figure 9: visual scale comparison; scaler is fitted on training only.
    scale_cols = ["dur", "sbytes", "rate", "sttl"]
    scale_sample = train[scale_cols].sample(min(20_000, len(train)), random_state=SEED)
    scaler = StandardScaler().fit(train[scale_cols])
    scaled = pd.DataFrame(scaler.transform(scale_sample), columns=scale_cols)
    scale_long = pd.concat([
        scale_sample.melt(var_name="feature", value_name="value").assign(transformation="Gốc"),
        scaled.melt(var_name="feature", value_name="value").assign(transformation="StandardScaler"),
    ], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.7))
    for ax, transform in zip(axes, ["Gốc", "StandardScaler"]):
        sub = scale_long[scale_long["transformation"] == transform]
        sns.boxplot(data=sub, x="feature", y="value", showfliers=False, color="#78a9d5", linewidth=.7, ax=ax)
        ax.set_title(transform)
        ax.set_xlabel("Đặc trưng")
        ax.set_ylabel("Giá trị" if transform == "Gốc" else "z-score")
        ax.tick_params(axis="x", labelrotation=35)
    fig.suptitle("Chuẩn hóa đưa các cột về cùng tâm và độ lệch chuẩn; không loại bỏ độ lệch phân phối", x=.02, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "scaling_visualization")

    run_info = {
        "seed": SEED,
        "train_file": train_file,
        "test_file": test_file,
        "train_rows": len(train),
        "test_rows": len(test),
        "raw_columns": train.shape[1],
        "input_features": len(features),
        "numeric_input_features": len(numeric),
        "categorical_input_features": len(CATEGORICAL),
        "figure_files": sorted(p.name for p in FIG.glob("*.pdf")),
        "note": "Figures and statistics regenerated from the repository's actual UNSW-NB15 partition CSVs.",
    }
    (ART / "generation_info.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(run_info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
