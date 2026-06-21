import glob
import pandas as pd

# 1. Get a list of all CSV file paths in your folder
# Change 'folder_path/' to your actual folder route
file_pattern = "./*.csv"
all_files = glob.glob(file_pattern)

# 2. Read each CSV file into a list of DataFrames
df_list = [pd.read_csv(file) for file in all_files]

# 3. Combine them all vertically into a single DataFrame
combined_df = pd.concat(df_list, ignore_index=True)

# 4. Save the final merged data to a new CSV file
combined_df.to_csv("combined_output.csv", index=False)