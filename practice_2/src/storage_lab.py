import pandas as pd
from pathlib import Path
import json
import sqlite3
import duckdb


RANDOM_STATE = 1337
CHUNKSIZE = 50_000

SMALL_BENCH_SIZE_STRINGS = 100_000
MEDIUM_BENCH_SIZE_STRINGS = 500_000
LARGE_BENCH_SIZE_STRINGS = 1_000_000


def check_schema(schema, df):
    errors = []
    for col_name, col_specs in schema['columns'].items():

        if col_name not in df.columns:
            if col_specs['required']:
                errors.append(f'Отсутствует обязательный столбец {col_name}')
            continue

        if not col_specs['nullable'] and df[col_name].isna().any(): errors.append(f'Встречаются NaN в not-nullable столбце {col_name}')
        if str(df[col_name].dtype) != col_specs['type']: errors.append(f"{col_name} Неверный тип данных. Ожидаем: {col_specs['type']}, Получили: {str(df[col_name].dtype)}")

    if errors: raise ValueError("Датасет не прошел проверку:\n" + "\n".join(errors))

def aggregate(df):
    return df.groupby(df['cut'].fillna('<MISSING>'))['price'].agg(['count', 'sum', 'mean']).sort_index()

def get_dtypes(schema):
    return {v['name']:v['type'] for _, v in schema['columns'].items()}

def aggregate_from_chunks(dataset_path, chunksize, schema):
    totals = {}
    for chunk in pd.read_csv(
        dataset_path, sep=',', encoding='utf-8', encoding_errors='strict',
        keep_default_na=False, na_values=schema['missing_values'],
        dtype=get_dtypes(schema), chunksize=chunksize):

        groupped = chunk.groupby(chunk['cut'].fillna('<MISSING>'))['price'].agg(['count', 'sum'])
        for row in groupped.itertuples():
            totals.setdefault(row.Index, [0,0,0])
            totals[row.Index][0] += row.count
            totals[row.Index][1] += row.sum

    for k, v in totals.items():
        count = v[0]
        summ = v[1]
        mean = summ / count if count > 0 else float('nan')
        v[2] = mean

        # print(f"{k:<10} {count:>6} {summ:>10} {mean:>10.2f}")

    totals_df = pd.DataFrame.from_dict(totals, orient='index', columns=['count', 'sum', 'mean'])
    totals_df.index.name = 'cut'
    totals_df = totals_df.sort_index()

    return totals_df

def aggregate_duckdb_vs_parquet(parquet_path, original_df):
    conn = duckdb.connect()
    try:
        conn.execute("SET threads=1")
        q = """
            SELECT COALESCE(cut, '<MISSING>') AS cut, COUNT(price) as count, CAST(SUM(price) AS BIGINT) as sum, AVG(price) as mean
                FROM read_parquet(?)
                GROUP BY cut
                ORDER BY cut
            """
        duckdb_df = conn.execute(q, [str(parquet_path)]).df().set_index('cut')
        pd.testing.assert_frame_equal(duckdb_df, aggregate(original_df), atol=1e-9, rtol=1e-9)
    finally:
        conn.close()


def generate_benchmark_csv(source_path, benchmark_dir_path, target_lenth):
    target_path = benchmark_dir_path / f"copy_for_benchmark_{str(target_lenth)}.csv"
    with (open(target_path, mode='w', encoding='utf-8', newline='') as bench,
        open(source_path, mode='r', encoding='utf-8', newline='') as source):
        header = source.readline()
        bench.writelines(header)

        source_body_lines = source.readlines()
        source_len = len(source_body_lines)

        if not source_body_lines[-1].endswith('\n'):
            source_body_lines[source_len - 1] += '\n'

        written = 0
        while written < target_lenth:
            to_write = source_body_lines[:target_lenth - written]
            bench.writelines(to_write)
            written += len(to_write)

    print(f"Нагрузочный csv экземпляр на {target_lenth} строк готов")


def main():
    base_dir = Path(__file__).resolve().parent.parent
    dataset_path = base_dir / 'data' / 'raw' / 'diamonds.csv'
    processed_dir_path = base_dir / 'data' / 'processed'
    processed_dir_path.mkdir(parents=True, exist_ok=True)

    with open(base_dir / 'artifacts' / 'source_schema.json') as schema_raw:
        schema = json.load(schema_raw)
    print('JSON схема датасета импортирована')

    schemas_cols = get_dtypes(schema)

    df = pd.read_csv(
        dataset_path, sep=',', encoding='utf-8', encoding_errors='strict',
        keep_default_na=False, na_values=schema['missing_values'],
        dtype=schemas_cols)
    print('Датасет загружен')

    # Изначальная проверка
    check_schema(schema, df)
    print('Датасет соответствует схеме')

    # Загружаем в формат parquet
    pf_source_path = base_dir / 'data' / 'processed' / 'source.parquet'
    df.to_parquet(pf_source_path, index=False, compression='snappy')

    restored = pd.read_parquet(pf_source_path)
    check_schema(schema, restored)
    print('Восстановленный из parquet датасет соответствует схеме')

    # Проверка формы
    is_passed = True
    is_passed = is_passed and restored.shape == df.shape
    is_passed = is_passed and restored.columns.equals(df.columns)
    if not is_passed:
        raise ValueError("Расхождения в столбцах и форме между датафреймами")
    print('Сверка формы и столбцов после восстановления из parquet пройдена')

    pd.testing.assert_frame_equal(
        aggregate(df),
        aggregate(restored),
        rtol=1e-9,
        atol=1e-9
    )
    print('Сверка содержимого датафреймов после восстановления из parquet пройдена')

    # Сверка значений выбранных полей (индекс, float, категории, цель)
    selected_fields = ['Unnamed: 0', 'carat', 'cut', 'table', 'price']
    for col in selected_fields:
        pd.testing.assert_series_equal(df[col], restored[col], rtol=1e-9, atol=1e-9)
    print('Сверка значений выбранных полей после восстановления из parquet пройдена')

    #==================== JSONL

    jsonl_path = processed_dir_path / 'sample.jsonl'

    sample_df = df.sample(1000, random_state=RANDOM_STATE)
    try:
        sample_df.to_json(
            path_or_buf=jsonl_path,
            orient='records',
            lines=True,
            force_ascii=True
        )
    except Exception as e:
        raise RuntimeError("[ERROR] JSONL не сохранен") from e
    
    print('JSONL сохранен')

    with open(jsonl_path, "r", encoding='utf-8') as jsonl_df:
        line_n = 1
        sample_df_cols = set(sample_df.columns)
        for line in jsonl_df:
            line_obj = json.loads(line)
            if set(line_obj.keys()) != sample_df_cols:
                raise ValueError(f"Строка {line_n}: ключи отличаются между датафреймом и jsonl семплом ")
            line_n += 1
        print('JSONL ключи проверены')

        if (line_n - 1) != len(sample_df):
            raise ValueError(f"Расхождение по кол-ву строк: jsonl: {line_n - 1}; sample_df: {len(sample_df)}")
        print('JSONL размер проверен') 

    #==================== SQLite

    db_path = processed_dir_path / 'sample.sqlite'

    conn = sqlite3.connect(db_path)
    try:
        sample_df.to_sql(
            name='observations',
            con=conn,
            if_exists='replace',
            index=False
        )

        cursor = conn.execute(
            """
            SELECT cut, COUNT(price) as count, SUM(price) as sum, AVG(price) as mean
                FROM observations
                GROUP BY cut
                ORDER BY cut
            """
            )
        
        sqlite_agg = pd.DataFrame(
            cursor.fetchall(),
            columns=['cut', 'count', 'sum', 'mean']
        ).set_index('cut')
        sample_df_agg = aggregate(sample_df)
        pd.testing.assert_frame_equal(
            sqlite_agg,
            sample_df_agg,
            rtol=1e-9,
            atol=1e-9
        )
        print('SQLite агрегат совпал с pandas на sample выборке 1000 строк:')
        print('\n======== sqlite sample (1000 rows) ========')
        print(sqlite_agg)
        print('===========================\n')

    finally:
        conn.close()


    #==================== chuncking & sqlite
    print('SQLite VS original DataFrame')
    agg_from_chunks = aggregate_from_chunks(dataset_path, CHUNKSIZE, schema)
    pd.testing.assert_frame_equal(agg_from_chunks, aggregate(df), rtol=1e-9, atol=1e-9)
    print('\tСверка агрегатов пройдена')

    #==================== DuckDB over parquet
    print('DuckDB + parquet VS original DF')
    aggregate_duckdb_vs_parquet(pf_source_path, df)
    print('\tСверка аггрегатов пройдена')


    #==================== Benchmark
    benchmark_dir_path = base_dir / 'data' / 'benchmark'
    benchmark_dir_path.mkdir(parents=True, exist_ok=True)
    
    generate_benchmark_csv(dataset_path, benchmark_dir_path, SMALL_BENCH_SIZE_STRINGS)
    generate_benchmark_csv(dataset_path, benchmark_dir_path, MEDIUM_BENCH_SIZE_STRINGS)
    generate_benchmark_csv(dataset_path, benchmark_dir_path, LARGE_BENCH_SIZE_STRINGS)

        





if __name__ == '__main__':
    main()