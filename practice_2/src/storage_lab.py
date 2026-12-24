import pandas as pd
from pathlib import Path
import io
import json
import sqlite3
import duckdb
import time


RANDOM_STATE = 1337
CHUNKSIZE = 50_000

SMALL_BENCH_SIZE_STRINGS = 100_000
MEDIUM_BENCH_SIZE_STRINGS = 500_000
LARGE_BENCH_SIZE_STRINGS = 1_000_000

PARQUET_PATH_PREFIX = "copy_for_benchmark_"
MEM_METHOD_DF = "оценка памяти DataFrame (memory_usage deep=True), не пик процесса"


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

def aggregate_from_chunks(dataset_path, chunksize, schema, usecols=None):
    totals = {}
    max_chunk_mem = 0
    for chunk in pd.read_csv(
        dataset_path, sep=',', encoding='utf-8', encoding_errors='strict',
        keep_default_na=False, na_values=schema['missing_values'],
        dtype=get_dtypes(schema), usecols=usecols, chunksize=chunksize):
        max_chunk_mem = max(max_chunk_mem, int(chunk.memory_usage(deep=True).sum()))

        groupped = chunk.groupby(chunk['cut'].fillna('<MISSING>'))['price'].agg(['count', 'sum'])
        for row in groupped.itertuples():
            totals.setdefault(row.Index, [0,0,0])
            totals[row.Index][0] += row.count
            totals[row.Index][1] += row.sum

    for _, v in totals.items():
        count = v[0]
        summ = v[1]
        mean = summ / count if count > 0 else float('nan')
        v[2] = mean

        # print(f"{k:<10} {count:>6} {summ:>10} {mean:>10.2f}")

    totals_df = pd.DataFrame.from_dict(totals, orient='index', columns=['count', 'sum', 'mean'])
    totals_df.index.name = 'cut'
    totals_df = totals_df.sort_index()

    return {"agg":totals_df, "mem":max_chunk_mem}

def aggregate_duckdb(parquet_path, all_cols=False):
    conn = duckdb.connect()
    try:
        conn.execute("SET threads=1")
        if all_cols:
            q = """
                WITH full_scan AS MATERIALIZED (SELECT * FROM read_parquet(?))
                SELECT COALESCE(cut, '<MISSING>') AS cut, COUNT(price) as count, CAST(SUM(price) AS BIGINT) as sum, AVG(price) as mean
                    FROM full_scan
                    GROUP BY cut
                    ORDER BY cut
                """
        else:
            q = """
                SELECT COALESCE(cut, '<MISSING>') AS cut, COUNT(price) as count, CAST(SUM(price) AS BIGINT) as sum, AVG(price) as mean
                    FROM read_parquet(?)
                    GROUP BY cut
                    ORDER BY cut
                """
        return conn.execute(q, [str(parquet_path)]).df().set_index('cut')
    finally:
        conn.close()


def generate_benchmark_csv(source_path, benchmark_dir_path, target_lenth):
    target_path = benchmark_dir_path / f"{PARQUET_PATH_PREFIX}{str(target_lenth)}.csv"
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

def to_parquet(csv_path, parquet_path, schema):
    schemas_cols = get_dtypes(schema)
    df = pd.read_csv(
            csv_path, sep=',', encoding='utf-8', encoding_errors='strict',
            keep_default_na=False, na_values=schema['missing_values'],
            dtype=schemas_cols)
    df.to_parquet(parquet_path, index=False, compression='snappy')
    return df

def make_record(rows, mode, repeat, seconds, file_bytes, memory_value, memory_method, status):
    return {
        "rows":rows,
        "mode":mode,
        "repeat":repeat,
        "seconds":seconds,
        "file_bytes":file_bytes,
        "memory_value":memory_value,
        "memory_method":memory_method,
        "status":status
    }

def read_df_with_schema(dataset_path, schema, usecols=None):
    schemas_cols = get_dtypes(schema)
    df = pd.read_csv(
            dataset_path, sep=',', encoding='utf-8', encoding_errors='strict',
            keep_default_na=False, na_values=schema['missing_values'],
            dtype=schemas_cols, usecols=usecols)
    return df


def run_sensitivity(benchmark_dir_path, reports_dir_path, schema):
    rows = MEDIUM_BENCH_SIZE_STRINGS
    csv_path = benchmark_dir_path / f"{PARQUET_PATH_PREFIX}{rows}.csv"
    parquet_path = benchmark_dir_path / f"{PARQUET_PATH_PREFIX}{rows}.parquet"
    csv_bytes = csv_path.stat().st_size
    parquet_bytes = parquet_path.stat().st_size
    selected_cols = ['cut', 'price']

    ref_agg = aggregate(read_df_with_schema(csv_path, schema))
    sens_records = []

    # 1. Чувствительность к размеру пакета (25k, 50k, 100k)
    for cs in (25_000, 50_000, 100_000):
        mode = f"csv_chunked_{cs // 1000}k"
        for repeat in range(1, 4):
            t0 = time.perf_counter()
            res = aggregate_from_chunks(csv_path, cs, schema)
            sec = time.perf_counter() - t0
            sens_records.append(make_record(rows, mode, repeat, sec, csv_bytes, res["mem"], MEM_METHOD_DF, 'ok'))
        pd.testing.assert_frame_equal(ref_agg, res["agg"], rtol=1e-9, atol=1e-9)

    # 2. Чувствительность к выбору столбцов (все 11 vs только ['cut', 'price'])
    for label, cols in (('all_cols', None), ('selected_cols', selected_cols)):
        for repeat in range(1, 4):
            t0 = time.perf_counter()
            tmp_df = read_df_with_schema(csv_path, schema, usecols=cols)
            agg_full = aggregate(tmp_df)
            sec = time.perf_counter() - t0
            mem = int(tmp_df.memory_usage(deep=True).sum())
            sens_records.append(make_record(rows, f"csv_full_{label}", repeat, sec, csv_bytes, mem, MEM_METHOD_DF, 'ok'))

            t0 = time.perf_counter()
            res_ch = aggregate_from_chunks(csv_path, CHUNKSIZE, schema, usecols=cols)
            sec = time.perf_counter() - t0
            sens_records.append(make_record(rows, f"csv_chunked_{label}", repeat, sec, csv_bytes, res_ch["mem"], MEM_METHOD_DF, 'ok'))

            t0 = time.perf_counter()
            agg_duck = aggregate_duckdb(parquet_path, all_cols=(cols is None))
            sec = time.perf_counter() - t0
            sens_records.append(make_record(rows, f"parquet_duckdb_{label}", repeat, sec, parquet_bytes, '', 'not_measured', 'ok'))

        pd.testing.assert_frame_equal(ref_agg, agg_full, rtol=1e-9, atol=1e-9)
        pd.testing.assert_frame_equal(ref_agg, res_ch["agg"], rtol=1e-9, atol=1e-9)
        pd.testing.assert_frame_equal(ref_agg, agg_duck, rtol=1e-9, atol=1e-9)

    sens_path = reports_dir_path / 'storage_sensitivity.csv'
    sens_df = pd.DataFrame(sens_records)
    sens_df.to_csv(sens_path, index=False, encoding='utf-8')
    print(f"\nКонтрольные эксперименты сохранены: {sens_path} ({len(sens_df)} строк)")
    print(sens_df.groupby('mode')['seconds'].median())


def run_diagnostics(schema):
    # 5-строчный пример: пропуск числового price (строка 3) + пустая категория cut (строка 4)
    sample_csv = "cut,price\nIdeal,100\nIdeal,200\nIdeal,\n,400\nFair,500\n"
    diag_df = pd.read_csv(
        io.StringIO(sample_csv), keep_default_na=False,
        na_values=schema['missing_values'], dtype={'cut': 'str', 'price': 'float64'}
    )
    actual = aggregate(diag_df)
    expected = pd.DataFrame(
        {'count': [1, 1, 2], 'sum': [400.0, 500.0, 300.0], 'mean': [400.0, 500.0, 150.0]},
        index=pd.Index(['<MISSING>', 'Fair', 'Ideal'], name='cut')
    )
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-9, atol=1e-9)
    print('\n======== Диагностика (5 строк: пропуск price, пустой cut, ручной расчет) ========')
    print(actual)

    # Повреждённое число -> должна быть явная ошибка ValueError, а не тихий NaN
    bad_csv = "cut,price\nIdeal,abc\n"
    try:
        pd.read_csv(io.StringIO(bad_csv), keep_default_na=False, na_values=schema['missing_values'], dtype={'cut': 'str', 'price': 'float64'})
        raise AssertionError("Ожидалась ошибка ValueError на повреждённом числе 'abc'")
    except ValueError as err:
        print(f"Повреждённое число 'abc' поймано явно (ValueError): {err}")


def main():
    base_dir = Path(__file__).resolve().parent.parent
    dataset_path = base_dir / 'data' / 'raw' / 'diamonds.csv'
    processed_dir_path = base_dir / 'data' / 'processed'
    processed_dir_path.mkdir(parents=True, exist_ok=True)

    with open(base_dir / 'artifacts' / 'source_schema.json') as schema_raw:
        schema = json.load(schema_raw)
    print('JSON схема датасета импортирована')

    df = read_df_with_schema(dataset_path, schema)
    print('Датасет загружен')

    # Изначальная проверка
    check_schema(schema, df)
    print('Датасет соответствует схеме')

    # Загружаем в формат parquet
    pf_source_path = base_dir / 'data' / 'processed' / 'source.parquet'
    to_parquet(dataset_path, pf_source_path, schema)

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


    #==================== chunking
    print('Chunked CSV VS original DataFrame')
    agg_from_chunks = aggregate_from_chunks(dataset_path, CHUNKSIZE, schema)["agg"]
    pd.testing.assert_frame_equal(agg_from_chunks, aggregate(df), rtol=1e-9, atol=1e-9)
    print('\tСверка агрегатов пройдена')

    #==================== DuckDB over parquet
    print('DuckDB + parquet VS original DF')
    pd.testing.assert_frame_equal(aggregate_duckdb(pf_source_path), aggregate(df), atol=1e-9, rtol=1e-9)
    print('\tСверка аггрегатов пройдена')


    #==================== Benchmark
    benchmark_dir_path = base_dir / 'data' / 'benchmark'
    benchmark_dir_path.mkdir(parents=True, exist_ok=True)
    
    generate_benchmark_csv(dataset_path, benchmark_dir_path, SMALL_BENCH_SIZE_STRINGS)
    generate_benchmark_csv(dataset_path, benchmark_dir_path, MEDIUM_BENCH_SIZE_STRINGS)
    generate_benchmark_csv(dataset_path, benchmark_dir_path, LARGE_BENCH_SIZE_STRINGS)

    #=================== Validate bench_csv
    records = []
    for bench_length in (ls := [SMALL_BENCH_SIZE_STRINGS, MEDIUM_BENCH_SIZE_STRINGS, LARGE_BENCH_SIZE_STRINGS]):
        file_name = str(PARQUET_PATH_PREFIX) + str(bench_length) 
        path = benchmark_dir_path / f"{file_name}.csv"
        out_path = benchmark_dir_path / f"{file_name}.parquet"

        for repeat in range(1,4):

            t0 = time.perf_counter()
            mem_bench_df = to_parquet(path, out_path, schema)
            res_time = time.perf_counter() - t0

            mem = int(mem_bench_df.memory_usage(deep=True).sum())

            records.append(make_record(bench_length, 'convert_to_parquet', 
                                       repeat, res_time, out_path.stat().st_size, 
                                       mem, 'оценка памяти DataFrame (memory_usage deep=True), не пик процесса', 'ok'))
  
            print(f"{res_time:.4f} сек. на конвертацию в {out_path.name}")


            t0 = time.perf_counter()
            bench_full_df = read_df_with_schema(path, schema)
            agg_full_df = aggregate(bench_full_df)
            res_time = time.perf_counter() - t0
            mem = int(bench_full_df.memory_usage(deep=True).sum())

            records.append(make_record(bench_length, 'csv_full_pandas', 
                                       repeat, res_time, path.stat().st_size, 
                                       mem, 'оценка памяти DataFrame (memory_usage deep=True), не пик процесса', 'ok'))

            t0 = time.perf_counter()
            chuncking_res = aggregate_from_chunks(path, CHUNKSIZE, schema)
            res_time = time.perf_counter() - t0
            records.append(make_record(bench_length, 'csv_chunked_pandas', 
                                       repeat, res_time, path.stat().st_size, 
                                       chuncking_res["mem"], 'оценка памяти DataFrame (memory_usage deep=True), не пик процесса', 'ok'))

            t0 = time.perf_counter()
            agg_duckdb = aggregate_duckdb(out_path)
            res_time = time.perf_counter() - t0
            records.append(make_record(bench_length, 'parquet_duckdb', 
                                       repeat, res_time, out_path.stat().st_size, 
                                       '', 'not_measured', 'ok'))

        pd.testing.assert_frame_equal(agg_full_df, chuncking_res["agg"], rtol=1e-9, atol=1e-9)
        pd.testing.assert_frame_equal(agg_full_df, agg_duckdb, rtol=1e-9, atol=1e-9)
        print(f"Сверка агрегатов на {bench_length} строк пройдена")




    reports_dir_path = base_dir / 'reports'
    reports_dir_path.mkdir(parents=True, exist_ok=True)
    benchmark_csv_path = reports_dir_path / 'storage_benchmark.csv'

    bench_results_df = pd.DataFrame(records)
    bench_results_df.to_csv(benchmark_csv_path, index=False, encoding='utf-8')
    print(f"\nТаблица замеров сохранена: {benchmark_csv_path} ({len(bench_results_df)} строк)")

    medians = bench_results_df.groupby(['rows', 'mode'])['seconds'].median()
    print('\n======== Медианы времени (в секундах) ========')
    print(medians)
    print('========================================')

    run_sensitivity(benchmark_dir_path, reports_dir_path, schema)
    run_diagnostics(schema)





if __name__ == '__main__':
    main()