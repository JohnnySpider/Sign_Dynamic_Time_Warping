import pandas as pd

# Load parquet
df = pd.read_parquet("C:\\Users\\Joao\\Documents\\UnB\\SIGN\\dtw\\bom_dia_1.parquet")

# Show dataframe info
print(df.info())

# Show first 5 rows
print(df.head())

# If you want all columns (since parquet can be very wide):
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 2000)

print(df.head(10))  # first 10 frames
