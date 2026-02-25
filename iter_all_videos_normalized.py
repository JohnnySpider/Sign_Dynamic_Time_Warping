import cv2
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from itertools import combinations
import warnings

# --- Configurações ---

DATA_DIR = 'olas'
OUTPUT_DIR = 'comparativos_output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_all_2d_columns(df: pd.DataFrame) -> list[str]:
    """Retorna todas as colunas x e y de pose e hands."""
    return [col for col in df.columns if col.endswith(('_x', '_y'))]

def normalize_pose_scale(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Normaliza os pontos de cada frame.
    Centraliza o esqueleto no (0,0) e o escala para que o tamanho máximo seja 1.0.
    """
    df_norm = df.copy()
    x_cols = [c for c in cols if c.endswith('_x')]
    y_cols = [c for c in cols if c.endswith('_y')]
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        
        for i, row in df_norm.iterrows():
            x_vals = row[x_cols].values.astype(float)
            y_vals = row[y_cols].values.astype(float)
            
            # Pula frames onde o corpo não foi detectado (tudo NaN)
            if np.isnan(x_vals).all() or np.isnan(y_vals).all():
                continue
                
            # 1. Translação: Mover o centroide para a origem (0,0)
            x_center = np.nanmean(x_vals)
            y_center = np.nanmean(y_vals)
            
            x_centered = x_vals - x_center
            y_centered = y_vals - y_center
            
            # 2. Escala: Encontrar a distância máxima do centroide e usar como fator
            distances = np.sqrt(x_centered**2 + y_centered**2)
            max_dist = np.nanmax(distances)
            
            if max_dist > 0:
                x_scaled = x_centered / max_dist
                y_scaled = y_centered / max_dist
            else:
                x_scaled = x_centered
                y_scaled = y_centered
                
            # Atualiza o dataframe
            df_norm.loc[i, x_cols] = x_scaled
            df_norm.loc[i, y_cols] = y_scaled
            
    return df_norm

def plot_debug_dtw(path, df1: pd.DataFrame, df2: pd.DataFrame, distance, outputprefix) -> None:
    """Gera um gráfico do caminho de alinhamento (Warping Path)."""
    path_x = [p[0] for p in path]
    path_y = [p[1] for p in path]

    plt.figure(figsize=(8, 6))
    plt.plot(path_x, path_y, color='blue', label='Caminho DTW')
    plt.plot([0, len(df1)], [0, len(df2)], color='red', linestyle='--', label='Alinhamento Linear')
    plt.title(f'Análise de Sincronia Temporal\nDistância Total: {distance:.2f}')
    plt.xlabel('Frames: Vídeo Referência')
    plt.ylabel('Frames: Vídeo Usuário')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"debug/debug_{outputprefix}.png")
    plt.close()

def get_dtw_path(df1_norm: pd.DataFrame, df2_norm: pd.DataFrame, cols: list[str]):
    """Calcula DTW usando as coordenadas NORMALIZADAS."""
    s1 = df1_norm[cols].ffill().bfill().fillna(0).values
    s2 = df2_norm[cols].ffill().bfill().fillna(0).values
    
    print(f"Calculando alinhamento DTW para {len(cols)//2} pontos...")
    distance, path = fastdtw(s1, s2, dist=euclidean)
    
    avg_path_dist = distance / len(path)
    print(f"\n--- DEBUG DTW ---")
    print(f"Distância Total (Normalizada): {distance:.4f}")
    print(f"Distância Média por Frame: {avg_path_dist:.4f}")
    
    # O valor de alerta diminui porque as distâncias agora são decimais baseadas na escala (0 a 1)
    if avg_path_dist > 5.0: 
        print("⚠️ ALERTA: Sinais muito divergentes detectados!")
    print("-----------------\n")
    
    return path, distance

def process_video(vid1_path, vid2_path, df1_orig: pd.DataFrame, df2_orig: pd.DataFrame, 
                  df1_norm: pd.DataFrame, df2_norm: pd.DataFrame, path, cols: list[str], 
                  output_path, outputprefix):
    cap1 = cv2.VideoCapture(vid1_path)
    cap2 = cv2.VideoCapture(vid2_path)
    
    width = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap1.get(cv2.CAP_PROP_FPS))
    
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width * 2, height))

    unique_points = sorted(list(set([c.rsplit('_', 1)[0] for c in cols])))
    point_errors = {pt: [] for pt in unique_points}
    temporal_errors = []

    print("Carregando frames na memória...")
    frames1, frames2 = [], []
    while True:
        ret1, f1 = cap1.read()
        if not ret1: break
        frames1.append(f1)
    while True:
        ret2, f2 = cap2.read()
        if not ret2: break
        f2 = cv2.resize(f2, (width, height))
        frames2.append(f2)

    print("Renderizando vídeo comparativo...")
    for idx1, idx2 in path:
        f1 = frames1[min(idx1, len(frames1)-1)].copy()
        f2 = frames2[min(idx2, len(frames2)-1)].copy()

        current_frame_dist = 0
        valid_points = 0
        
        for pt in unique_points:
            # Posições ORIGINAIS para desenhar o ponto na imagem
            p1_orig_xy = df1_orig.loc[min(idx1, len(df1_orig)-1), [f"{pt}_x", f"{pt}_y"]].values
            p2_orig_xy = df2_orig.loc[min(idx2, len(df2_orig)-1), [f"{pt}_x", f"{pt}_y"]].values

            # Posições NORMALIZADAS para o cálculo de erro
            p1_norm_xy = df1_norm.loc[min(idx1, len(df1_norm)-1), [f"{pt}_x", f"{pt}_y"]].values
            p2_norm_xy = df2_norm.loc[min(idx2, len(df2_norm)-1), [f"{pt}_x", f"{pt}_y"]].values

            if not np.isnan(p1_norm_xy).any() and not np.isnan(p2_norm_xy).any():
                dist = euclidean(p1_norm_xy, p2_norm_xy)
                point_errors[pt].append(dist)
                current_frame_dist += dist
                valid_points += 1

            # Desenha usando coordenadas originais
            if not np.isnan(p1_orig_xy).any():
                cv2.circle(f1, (int(p1_orig_xy[0]*width), int(p1_orig_xy[1]*height)), 3, (0, 255, 0), -1)
            if not np.isnan(p2_orig_xy).any():
                cv2.circle(f2, (int(p2_orig_xy[0]*width), int(p2_orig_xy[1]*height)), 3, (0, 0, 255), -1)

        avg_dist = current_frame_dist / valid_points if valid_points > 0 else 1
        temporal_errors.append(avg_dist)
        

        score = max(0, 100 - (avg_dist * 200)) 
        color = (0, int(255 * (score/100)), int(255 * (1 - score/100)))

        merged = np.hstack((f1, f2))
        cv2.putText(merged, f"Score: {int(score)}%", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        out.write(merged)

    cap1.release(); cap2.release(); out.release()
    
    plt.figure(figsize=(10, 4))
    plt.plot(temporal_errors, color='orange')
    plt.title("Divergência frame a frame (Coordenadas Normalizadas)")
    plt.ylabel("Erro")
    plt.savefig(f"temporal/temporal_error_{outputprefix}.png")
    plt.close()

    return point_errors

def plot_final_analysis(errors, outputprefix)-> None:
    avg_errors = {pt: np.mean(err) for pt, err in errors.items() if err}
    sorted_items = sorted(avg_errors.items(), key=lambda x: x[1], reverse=True)[:25]
    
    if not sorted_items:
        print("Nenhum erro para plotar.")
        return

    names, values = zip(*sorted_items)
    plt.figure(figsize=(10, 8))
    plt.barh(names, values, color='salmon')
    plt.xlabel('Erro Médio Normalizado')
    plt.title('Top 25 Pontos com Maior Erro')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(f"error/bar_error_{outputprefix}.png")
    plt.close()

if __name__ == "__main__":
    signals_map = []
    
    for folder in ["debug", "temporal", "error", "videos"]:
        os.makedirs(folder, exist_ok=True)

    if not os.path.exists(DATA_DIR):
        print(f"Erro: DATA_DIR '{DATA_DIR}' não encontrado.")
    else:
        for signal_name in os.listdir(DATA_DIR):
            signal_path = os.path.join(DATA_DIR, signal_name)
            if os.path.isdir(signal_path):
                files = os.listdir(signal_path)
                parquets = [f for f in files if f.endswith('.parquet')]
                
                for p in parquets:
                    base_name = p.replace('.parquet', '')
                    video_file = base_name + '.mp4'
                    if video_file in files:
                        signals_map.append({
                            'signal_group': signal_name,
                            'name': base_name,
                            'video': os.path.join(signal_path, video_file),
                            'parquet': os.path.join(signal_path, p)
                        })

    all_pairs = list(combinations(signals_map, 2))
    print(f"Total de sinais encontrados: {len(signals_map)}")
    print(f"Total de comparações a realizar: {len(all_pairs)}")

    for signal_a, signal_b in all_pairs:
        print(f"\n--- Processando: {signal_a['name']} VS {signal_b['name']} ---")
        
        df1 = pd.read_parquet(signal_a['parquet'])
        df2 = pd.read_parquet(signal_b['parquet'])
        
        cols1 = set(get_all_2d_columns(df1))
        cols2 = set(get_all_2d_columns(df2))
        common_cols = sorted(list(cols1.intersection(cols2)))

        # APLICA A NORMALIZAÇÃO AQUI
        df1_norm = normalize_pose_scale(df1, common_cols)
        df2_norm = normalize_pose_scale(df2, common_cols)

        output_prefix = f"cmp_{signal_a['name']}_vs_{signal_b['name']}"
        output_video = f"videos/{output_prefix}_video.mp4"
        
        try:
            # Usar coordenadas normalizadas para matemática/DTW
            sync_path, total_distance = get_dtw_path(df1_norm, df2_norm, common_cols)
            
            plot_debug_dtw(sync_path, df1_norm, df2_norm, total_distance, output_prefix)
            
            # Passar ambos os DFs (originais para o vídeo, normalizados para cálculo de erro do frame)
            errors_data = process_video(
                signal_a['video'], signal_b['video'], 
                df1, df2,  
                df1_norm, df2_norm, 
                sync_path, common_cols, 
                output_video, output_prefix
            )
            
            plot_final_analysis(errors_data, output_prefix)
            print(f"Sucesso: {output_video} gerado.")
            
        except Exception as e:
            print(f"Erro ao processar par {signal_a['name']} e {signal_b['name']}: {e}")

    print("\nProcessamento de todas as combinações concluído.")