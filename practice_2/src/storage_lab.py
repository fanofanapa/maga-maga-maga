import pandas as pd
from pathlib import Path
import json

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
    return df.groupby('cut', dropna=False)['price'].agg(['count', 'sum', 'mean']).sort_index()
    

def main():
    base_dir = Path(__file__).resolve().parent.parent
    dataset_path = base_dir / 'data' / 'raw' / 'diamonds.csv'
    processed_dir_path = base_dir / 'data' / 'processed'
    processed_dir_path.mkdir(parents=True, exist_ok=True)

    with open(base_dir / 'artifacts' / 'source_schema.json') as schema_raw:
        schema = json.load(schema_raw)
    print('JSON схема датасета импортирована')

    schemas_cols = {v['name']:v['type'] for _, v in schema['columns'].items()}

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



if __name__ == '__main__':
    main()