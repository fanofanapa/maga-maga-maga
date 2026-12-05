import pandas as pd
from pathlib import Path
import hashlib

# пути 
base_dir = Path(__file__).resolve().parent.parent
dataset_path = base_dir / 'data' / 'raw' / 'diamonds.csv'


# хеш
digest = hashlib.sha256()

with dataset_path.open('rb') as binary_stream:
    for block in iter(lambda: binary_stream.read(1024 * 1024), b''):
        digest.update(block)

print(f'sha256: {digest.hexdigest()}')


# данные 
df = pd.read_csv(dataset_path, nrows=1000, sep=',', encoding='utf-8', encoding_errors='strict')

# print(f'Строк: {df.shape[0]}\nCтолбцов: {df.shape[1]}')
print(f'Размер: {(dataset_path.stat().st_size / (1024 * 1024)):.2f} MiB')

total_shape = {'rows':0, 'cols':0}
total_shape['cols']= df.shape[1]
for chunk in pd.read_csv(dataset_path, chunksize=10_000, sep=',', encoding='utf-8', encoding_errors='strict'):
    total_shape['rows'] += chunk.shape[0]


print(f'Строк: {total_shape['rows']}\nСтолбцов: {total_shape['cols']}\n')
print(df.dtypes, '\n')
print('Sample: \n', df.sample(10))




