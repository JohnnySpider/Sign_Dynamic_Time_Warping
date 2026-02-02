import cv2
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean

# --- Configurações ---
VIDEO_1_PATH = 'videos/bom_dia_1.mp4'
VIDEO_2_PATH = 'videos/bom_dia_2.mp4'
OUTPUT_VIDEO_PATH = 'comparativo_total_2d.mp4'
PARQUET_1 = 'parquets/bom_dia_1.parquet'
PARQUET_2 = 'parquets/bom_dia_2.parquet'

def get_all_2d_columns(df):
    """Retorna todas as colunas x e y de pose e hands."""
    return [col for col in df.columns if col.endswith(('_x', '_y'))]

def get_dtw_path(df1, df2, cols):
    s1 = df1[cols].ffill().bfill().fillna(0).values
    s2 = df2[cols].ffill().bfill().fillna(0).values
    print(f"Calculando alinhamento DTW para {len(cols)//2} pontos...")
    distance, path = fastdtw(s1, s2, dist=euclidean)
    return path

def process_video(vid1_path, vid2_path, df1, df2, path, cols, output_path):
    cap1, cap2 = cv2.VideoCapture(vid1_path), cv2.VideoCapture(vid2_path)
    width = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap1.get(cv2.CAP_PROP_FPS))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width * 2, height))

    # Identificar prefixos dos pontos (ex: pose_0, hand0_1)
    unique_points = sorted(list(set([c.rsplit('_', 1)[0] for c in cols])))
    point_errors = {pt: [] for pt in unique_points}

    print("Lendo frames...")
    frames1, frames2 = [], []
    while True:
        ret1, f1 = cap1.read()
        ret2, f2 = cap2.read()
        if not ret1 or not ret2: break
        frames1.append(f1); frames2.append(f2)

    print("Renderizando vídeo e calculando métricas...")
    for idx1, idx2 in path:
        f1 = frames1[min(idx1, len(frames1)-1)].copy()
        f2 = frames2[min(idx2, len(frames2)-1)].copy()

        total_frame_dist = 0
        
        # Desenhar cada ponto detectado
        for pt in unique_points:
            p1_xy = df1.loc[idx1, [f"{pt}_x", f"{pt}_y"]].values
            p2_xy = df2.loc[idx2, [f"{pt}_x", f"{pt}_y"]].values

            if not np.isnan(p1_xy).any() and not np.isnan(p2_xy).any():
                dist = euclidean(p1_xy, p2_xy)
                point_errors[pt].append(dist)
                total_frame_dist += dist

                # Desenha no vídeo (Verde para vídeo 1, Vermelho para vídeo 2)
                cv2.circle(f1, (int(p1_xy[0]*width), int(p1_xy[1]*height)), 4, (0, 255, 0), -1)
                cv2.circle(f2, (int(p2_xy[0]*width), int(p2_xy[1]*height)), 4, (0, 0, 255), -1)

        # UI de Score
        avg_dist = total_frame_dist / len(unique_points)
        score = max(0, 100 - (avg_dist * 400)) # Ajuste este fator para sensibilidade
        color = (0, int(255 * (score/100)), int(255 * (1 - score/100)))

        merged = np.hstack((f1, f2))
        cv2.putText(merged, f"Geral: {int(score)}%", (width - 150, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        out.write(merged)

    cap1.release(); cap2.release(); out.release()
    return point_errors

def plot_final_analysis(errors):
    """Gera gráfico de barras com a divergência média de cada ponto."""
    avg_errors = {pt: np.mean(err) for pt, err in errors.items() if err}
    # Ordenar pelos 30 pontos com maior erro para o gráfico não ficar gigante
    sorted_items = sorted(avg_errors.items(), key=lambda x: x[1], reverse=True)[:30]
    names, values = zip(*sorted_items)

    plt.figure(figsize=(10, 8))
    plt.barh(names, values, color='salmon')
    plt.xlabel('Distância Média (Erro)')
    plt.title('Top 30 Pontos com Maior Divergência (2D)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    if os.path.exists(PARQUET_1) and os.path.exists(PARQUET_2):
        df1, df2 = pd.read_parquet(PARQUET_1), pd.read_parquet(PARQUET_2)
        target_cols = get_all_2d_columns(df1)
        
        sync_path = get_dtw_path(df1, df2, target_cols)
        errors_data = process_video(VIDEO_1_PATH, VIDEO_2_PATH, df1, df2, sync_path, target_cols, OUTPUT_VIDEO_PATH)
        
        print("Vídeo pronto. Gerando análise estatística...")
        plot_final_analysis(errors_data)