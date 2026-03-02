import pandas as pd

print("Insira o path para o arquivo parquet:")
path = input()

df = pd.read_parquet(path)

# --- Export to CSV ---
nome_original = path.replace('\\', '/').rsplit('/', 1)[-1]
nome_destino = nome_original.rsplit('.', 1)[0]
csv_name = f"{nome_destino}.csv"

# Save dataframe to CSV
df.to_csv(csv_name, index=False)

print(f"\nSucesso! Arquivo CSV salvo em: {csv_path}")