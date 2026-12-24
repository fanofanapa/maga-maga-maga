from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SEED = 1337
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_CSV_PATH = BASE_DIR / "data" / "raw" / "diamonds.csv"
RAW_SHA_PATH = BASE_DIR / "data" / "raw" / "diamonds.csv.sha256"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SOURCE_PARQUET_PATH = PROCESSED_DIR / "source.parquet"
SCHEMA_PATH = BASE_DIR / "artifacts" / "source_schema.json"
MANIFEST_PATH = BASE_DIR / "artifacts" / "split_manifest.json"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

CUTS = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']
COLORS = ['D', 'E', 'F', 'G', 'H', 'I', 'J']
CLARITIES = ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']
DEPTH_DIFF_MAX_PP = 20.0

REJECTED_PATH = BASE_DIR / "reports" / "rejected_rows.csv"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_ids(series: pd.Series) -> str:
    payload = ",".join(str(x) for x in sorted(series.tolist())).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()

def check_schema(schema: dict, df: pd.DataFrame) -> None:
    errors = []
    for col_name, col_specs in schema["columns"].items():
        if col_name not in df.columns:
            if col_specs["required"]:
                errors.append(f"Отсутствует обязательный столбец {col_name}")
            continue
        if not col_specs["nullable"] and df[col_name].isna().any():
            errors.append(f"Встречаются NaN в not-nullable столбце {col_name}")
        if str(df[col_name].dtype) != col_specs["type"]:
            errors.append(
                f"{col_name}: ожидался тип {col_specs['type']}, получен {df[col_name].dtype}"
            )
    if errors:
        raise ValueError("Датасет не прошёл проверку схемы:\n" + "\n".join(errors))

def apply_rule(df, mask, rule, reason, rejected):
    bad_ids = df.loc[mask, "row_id"]
    for rid in bad_ids:
        rejected.append({"row_id": int(rid), "rule": rule, "reason": reason})
    print(f"  {rule}: исключено {len(bad_ids)}")
    return df[~mask].copy()

def build_eda_figures_and_stats(train_df: pd.DataFrame, rejected_by_rule: dict, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Распределение целевой переменной price (только train)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(train_df["price"], bins=50, color="#3b82f6", edgecolor="white", linewidth=0.4)
    med = train_df["price"].median()
    mean = train_df["price"].mean()
    ax.axvline(med, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Медиана: ${med:,.0f}")
    ax.axvline(mean, color="#16a34a", linestyle="-.", linewidth=1.5, label=f"Среднее: ${mean:,.0f}")
    ax.set_title("Распределение целевой переменной price (train)")
    ax.set_xlabel("Цена, USD")
    ax.set_ylabel("Число наблюдений")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "01_target_price_dist.png", dpi=150)
    plt.close(fig)

    # 2. Пропуски в train и итоги карантина до разбиения
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    miss_pct = train_df.drop(columns=["row_id", "group_id"]).isna().mean() * 100
    ax1.bar(miss_pct.index, miss_pct.values, color="#64748b")
    ax1.set_title("Доля пропусков в train (%)")
    ax1.set_ylabel("Пропуски, %")
    ax1.set_ylim(0, 5)
    ax1.tick_params(axis="x", rotation=45)
    ax1.grid(axis="y", alpha=0.3)

    rules = list(rejected_by_rule.keys())
    counts = list(rejected_by_rule.values())
    bars = ax2.bar(rules, counts, color=["#ef4444", "#f97316", "#eab308"])
    for bar, val in zip(bars, counts):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2, str(val), ha="center", va="bottom", fontsize=9)
    ax2.set_title("Исключённые строки по правилам карантина")
    ax2.set_ylabel("Число строк")
    ax2.set_ylim(0, max(counts) * 1.15)
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "02_missing_and_cleaning.png", dpi=150)
    plt.close(fig)

    # 3. Числовой разбор: carat vs price (только train)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(train_df["carat"], train_df["price"], s=4, alpha=0.15, color="#2563eb")
    ax.set_title("Зависимость цены от массы камня: carat vs price (train)")
    ax.set_xlabel("Масса, карат")
    ax.set_ylabel("Цена, USD")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "03_carat_vs_price.png", dpi=150)
    plt.close(fig)

    # 4. Категориальный разбор: cut vs price (только train)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    groups = [train_df.loc[train_df["cut"] == c, "price"] for c in CUTS]
    ax.boxplot(groups, tick_labels=CUTS, showfliers=True, flierprops={"markersize": 2, "alpha": 0.2})
    ax.set_title("Распределение цены по качеству огранки cut (train)")
    ax.set_xlabel("Огранка (cut, от Fair к Ideal)")
    ax.set_ylabel("Цена, USD")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "04_cut_vs_price.png", dpi=150)
    plt.close(fig)
    print(f"Графики EDA (4 шт.) сохранены в {figures_dir}")

    # Проверка гипотезы по train: почему Ideal дешевле Premium/Fair по средней цене
    summary_all = train_df.groupby("cut").agg(
        count=("price", "count"),
        median_carat=("carat", "median"),
        mean_carat=("carat", "mean"),
        median_price=("price", "median"),
        mean_price=("price", "mean"),
    ).reindex(CUTS)

    one_ct = train_df[(train_df["carat"] >= 0.95) & (train_df["carat"] <= 1.05)]
    summary_1ct = one_ct.groupby("cut").agg(
        count_1ct=("price", "count"),
        median_price_1ct=("price", "median"),
        mean_price_1ct=("price", "mean"),
    ).reindex(CUTS)

    hyp_table = summary_all.join(summary_1ct)
    print("\n======== Проверка гипотезы на train (cut vs carat & price) ========")
    print(hyp_table.round(2).to_string())


def run_split_demonstration() -> None:
    # Отдельный учебный пример: 10 объектов x 3 записи = 30 строк
    rows = []
    rid = 1
    for obj_i in range(1, 11):
        for rec_j in range(1, 4):
            rows.append({"row_id": rid, "group_id": f"obj_{obj_i:02d}", "measurement": rec_j})
            rid += 1
    demo_df = pd.DataFrame(rows)

    # 1. Случайное разбиение по строкам (70 / 30)
    rand_train, rand_val = train_test_split(demo_df, test_size=0.30, random_state=SEED)
    rand_overlap = sorted(set(rand_train["group_id"]) & set(rand_val["group_id"]))

    # 2. Групповое разбиение по group_id целиком (70 / 30)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    g_tr_idx, g_va_idx = next(gss.split(demo_df, groups=demo_df["group_id"]))
    grp_train = demo_df.iloc[g_tr_idx]
    grp_val = demo_df.iloc[g_va_idx]
    grp_overlap = sorted(set(grp_train["group_id"]) & set(grp_val["group_id"]))
    assert len(grp_overlap) == 0, "Групповое разбиение допустило пересечение!"

    print("\n======== Демонстрация разбиения (10 объектов x 3 записи) ========")
    print(f"Случайное по строкам: train={len(rand_train)}, val={len(rand_val)}, общих group_id={len(rand_overlap)}: {rand_overlap}")
    print(f"Групповое по group_id: train={len(grp_train)}, val={len(grp_val)}, общих group_id={len(grp_overlap)}")
    print(f"  Группы train: {sorted(grp_train['group_id'].unique())}")
    print(f"  Группы val:   {sorted(grp_val['group_id'].unique())}")


def main() -> None:
    expected_sha = RAW_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = sha256_file(RAW_CSV_PATH)
    assert actual_sha == expected_sha, f"SHA-256 исходника не совпал: {actual_sha} != {expected_sha}"
    print(f"SHA-256 исходника подтверждён: {actual_sha[:12]}...")

    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)

    df = pd.read_parquet(SOURCE_PARQUET_PATH)
    check_schema(schema, df)
    print(f"Загружен source.parquet: {df.shape[0]} строк x {df.shape[1]} столбцов, схема ОК")


    assert df["Unnamed: 0"].is_unique
    df = df.rename(columns={"Unnamed: 0":"row_id"})
    initial_rows = len(df)

    rejected = []

    invalid_cut_mask = ~df["cut"].isin(CUTS)
    df = apply_rule(df, invalid_cut_mask, "invalid_cut", "cut вне справочника GIA", rejected)

    invalid_color_mask = ~df["color"].isin(COLORS)
    df = apply_rule(df, invalid_color_mask, "invalid_color", "color вне справочника GIA", rejected)

    invalid_clarity_mask = ~df["clarity"].isin(CLARITIES)
    df = apply_rule(df, invalid_clarity_mask, "invalid_clarity", "clarity вне справочника GIA", rejected)

    invalid_price_mask = df["price"].isna() | (df["price"] <= 0)
    df = apply_rule(df, invalid_price_mask, "invalid_price", "price без смысла для предметной области", rejected)

    invalid_carat_mask = (df["carat"] <= 0)
    df = apply_rule(df, invalid_carat_mask, "invalid_carat", "значение физически бессмысленно", rejected)

    invalid_dimensions = (df["x"] <= 0) | (df["y"] <= 0) | (df["z"] <= 0)
    df = apply_rule(df, invalid_dimensions, "invalid_dimension", "размеры камня физически бессмыслены", rejected)
        
    invalid_proportions_mask = (df["table"] <= 0) | (df["table"] > 100) | (df["depth"] <= 0)
    df = apply_rule(df, invalid_proportions_mask, "invalid_proportion", "пропорции физически бессмысленны", rejected)

    calc_depth = 100 * 2 * df['z'] / (df['x'] + df['y'])
    invalid_depth_formula_mask = (df['depth'] - calc_depth).abs() > DEPTH_DIFF_MAX_PP
    df = apply_rule(df, invalid_depth_formula_mask, "invalid_depth_formula", "расхождение depth с формулой 100*2*z/(x+y) > 20 п.п.", rejected)

    cols = [c for c in df.columns if c != 'row_id']
    exact_duplicate_mask = df.duplicated(subset=cols, keep='first')
    df = apply_rule(df, exact_duplicate_mask, "exact_duplicate", "прямой дубликат", rejected)

    clean_df = df.reset_index(drop=True)
    assert len(clean_df) + len(rejected) == initial_rows, "Баланс строк не сходится"

    REJECTED_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rejected, columns=["row_id", "rule", "reason"]).to_csv(
        REJECTED_PATH, index=False, encoding="utf-8"
    )
    print(f"Карантин сохранён: {REJECTED_PATH} ({len(rejected)} строк), осталось clean_df: {len(clean_df)}")

    featured_cols = [c for c in clean_df.columns if c not in ('row_id', 'price')]
    clean_df["group_id"] = clean_df.groupby(featured_cols, sort=True).ngroup()
    multi_price_groups = int((clean_df.groupby("group_id")["price"].nunique() > 1).sum())
    print("Одинаковые признаки при разной цене:", multi_price_groups, "групп")

    gss_train = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, hold_idx = next(gss_train.split(clean_df, groups=clean_df["group_id"]))  
    train_df = clean_df.iloc[train_idx].reset_index(drop=True)
    hold_df = clean_df.iloc[hold_idx].reset_index(drop=True)

    gss_test_val = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_idx, test_idx = next(gss_test_val.split(hold_df, groups=hold_df["group_id"])) 
    val_df = hold_df.iloc[val_idx].reset_index(drop=True)
    test_df = hold_df.iloc[test_idx].reset_index(drop=True)

    # Автопроверки целостности и отсутствия пересечений
    parts = {"train": train_df, "val": val_df, "test": test_df}
    for name, part in parts.items():
        assert part["row_id"].is_unique, f"Дубликаты row_id в {name}"
        assert part["price"].notna().all(), f"Пропуски в target (price) в {name}"

    for col in ("row_id", "group_id"):
        assert set(train_df[col]).isdisjoint(val_df[col]), f"Пересечение {col}: train и val"
        assert set(train_df[col]).isdisjoint(test_df[col]), f"Пересечение {col}: train и test"
        assert set(val_df[col]).isdisjoint(test_df[col]), f"Пересечение {col}: val и test"

    assert len(train_df) + len(val_df) + len(test_df) == len(clean_df), "Сумма строк частей != clean_df"
    union_ids = set(train_df["row_id"]) | set(val_df["row_id"]) | set(test_df["row_id"])
    assert union_ids == set(clean_df["row_id"]), "Объединение row_id частей != clean_df"
    print(
        f"Split 70/15/15 проверен (пересечений нет): "
        f"train={len(train_df)} ({len(train_df)/len(clean_df):.1%}), "
        f"val={len(val_df)} ({len(val_df)/len(clean_df):.1%}), "
        f"test={len(test_df)} ({len(test_df)/len(clean_df):.1%})"
    )

    # Сохранение train / val / test и split_manifest.json
    part_paths = {}
    part_row_id_sha = {}
    part_file_sha = {}
    for name, part in parts.items():
        out_path = PROCESSED_DIR / f"{name}.parquet"
        part.to_parquet(out_path, index=False)
        part_paths[name] = f"data/processed/{name}.parquet"
        part_row_id_sha[name] = sha256_ids(part["row_id"])
        part_file_sha[name] = sha256_file(out_path)

    manifest = {
        "source_csv_path": "data/raw/diamonds.csv",
        "source_csv_sha256": actual_sha,
        "source_parquet_path": "data/processed/source.parquet",
        "source_parquet_sha256": sha256_file(SOURCE_PARQUET_PATH),
        "prepared_date": datetime.now(timezone.utc).date().isoformat(),
        "method": "GroupShuffleSplit 70/15/15",
        "seed": SEED,
        "group_rule": "уникальная комбинация 9 входных признаков (groupby(..., sort=True).ngroup())",
        "row_counts": {
            "initial": initial_rows,
            "rejected_total": len(rejected),
            "rejected_by_rule": dict(Counter(r["rule"] for r in rejected)),
            "clean": len(clean_df),
            "unique_feature_groups": int(clean_df["group_id"].nunique()),
            "multi_price_feature_groups": multi_price_groups,
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "roles": {
            "row_id": "row_id",
            "group_id": "group_id",
            "target": "price",
            "features": featured_cols,
            "excluded_from_features": ["row_id", "group_id", "price"],
        },
        "files": part_paths,
        "part_row_id_sha256": part_row_id_sha,
        "part_file_sha256": part_file_sha,
        "checks": {
            "row_id_unique_in_each_part": True,
            "target_not_null_in_each_part": True,
            "row_id_disjoint": True,
            "group_id_disjoint": True,
            "row_id_union_matches_clean_df": True,
        },
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Манифест сохранен: {MANIFEST_PATH}")

    build_eda_figures_and_stats(train_df, manifest["row_counts"]["rejected_by_rule"], FIGURES_DIR)
    run_split_demonstration()
    

if __name__ == "__main__":
    main()
