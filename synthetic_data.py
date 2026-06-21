import pandas as pd

# 1. Read the raw file treating each line as a single field
# 'sep' uses a null byte so rows are not split by commas or spaces
df = pd.read_csv('synthetic_data/absa_balanced_dataset_10k.txt', sep='\0', header=None, names=['Raw_Data'])

# 2. Save it to a clean CSV file
df.to_csv('single_column_output.csv', index=False)