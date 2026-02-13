import cv2
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean

from itertools import combinations

# --- Configurações ---

DATA_DIR = 'olas'
OUTPUT_DIR = 'comparativos_output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_all_2d_columns(df: pd.DataFrame) -> list[str]:
    """Retorna todas as colunas x e y de pose e hands."""
    return [col for col in df.columns if col.endswith(('_x', '_y'))]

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

def get_dtw_path(df1: pd.DataFrame, df2: pd.DataFrame, cols: list[str]):
    """Calcula DTW e fornece métricas de erro para debugging."""
    s1 = df1[cols].ffill().bfill().fillna(0).values
    s2 = df2[cols].ffill().bfill().fillna(0).values
    
    print(f"Calculando alinhamento DTW para {len(cols)//2} pontos...")
    distance, path = fastdtw(s1, s2, dist=euclidean)
    
    # Métrica de confiança: Distância média por ponto no caminho
    avg_path_dist = distance / len(path)
    print(f"\n--- DEBUG DTW ---")
    print(f"Distância Total: {distance:.4f}")
    print(f"Distância Média por Frame: {avg_path_dist:.4f}")
    
    if avg_path_dist > 0.8: # Valor arbitrário para alerta
        print("⚠️ ALERTA: Sinais muito divergentes detectados!")
    print("-----------------\n")
    
    return path, distance

def process_video(vid1_path, vid2_path, df1: pd.DataFrame, df2: pd.DataFrame, path, cols: list[str], output_path, outputprefix):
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
        # Garantir que não estoure o índice do vídeo caso o DTW peça um frame inexistente
        f1 = frames1[min(idx1, len(frames1)-1)].copy()
        f2 = frames2[min(idx2, len(frames2)-1)].copy()

        current_frame_dist = 0
        valid_points = 0
        
        for pt in unique_points:
            p1_xy = df1.loc[min(idx1, len(df1)-1), [f"{pt}_x", f"{pt}_y"]].values
            p2_xy = df2.loc[min(idx2, len(df2)-1), [f"{pt}_x", f"{pt}_y"]].values

            if not np.isnan(p1_xy).any() and not np.isnan(p2_xy).any():
                dist = euclidean(p1_xy, p2_xy)
                point_errors[pt].append(dist)
                current_frame_dist += dist
                valid_points += 1

                cv2.circle(f1, (int(p1_xy[0]*width), int(p1_xy[1]*height)), 3, (0, 255, 0), -1)
                cv2.circle(f2, (int(p2_xy[0]*width), int(p2_xy[1]*height)), 3, (0, 0, 255), -1)

        avg_dist = current_frame_dist / valid_points if valid_points > 0 else 1
        temporal_errors.append(avg_dist)
        
        score = max(0, 100 - (avg_dist * 500)) 
        color = (0, int(255 * (score/100)), int(255 * (1 - score/100)))

        merged = np.hstack((f1, f2))
        cv2.putText(merged, f"Score: {int(score)}%", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        out.write(merged)

    cap1.release(); cap2.release(); out.release()
    
    # Plotar erro temporal para debug
    plt.figure(figsize=(10, 4))
    plt.plot(temporal_errors, color='orange')
    plt.title("Divergência frame a frame (DTW path)")
    plt.ylabel("Erro")
    plt.savefig(f"temporal/temporal_error_{outputprefix}.png")
    plt.close()

    return point_errors

def plot_final_analysis(errors, outputprefix)-> None:
    """Gera gráfico de barras com a divergência média de cada ponto."""
    avg_errors = {pt: np.mean(err) for pt, err in errors.items() if err}
    sorted_items = sorted(avg_errors.items(), key=lambda x: x[1], reverse=True)[:25]
    
    if not sorted_items:
        print("Nenhum erro para plotar.")
        return

    names, values = zip(*sorted_items)
    plt.figure(figsize=(10, 8))
    plt.barh(names, values, color='salmon')
    plt.xlabel('Erro Médio (Distância)')
    plt.title('Top 25 Pontos com Maior Erro')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(f"error/bar_error_{outputprefix}.png")
    plt.close()



if __name__ == "__main__":
    signals_map = []
    
    os.makedirs("debug", exist_ok=True)
    os.makedirs("temporal", exist_ok=True)
    os.makedirs("error", exist_ok=True)
    os.makedirs("videos", exist_ok=True)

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

    # 2. Gerar todas as combinações possíveis (All-to-All)
    all_pairs = list(combinations(signals_map, 2))
    print(f"Total de sinais encontrados: {len(signals_map)}")
    print(f"Total de comparações a realizar: {len(all_pairs)}")

    # 3. Loop sobre as combinações
    for signal_a, signal_b in all_pairs:
        print(f"\n--- Processando: {signal_a['name']} VS {signal_b['name']} ---")
        
        df1 = pd.read_parquet(signal_a['parquet'])
        df2 = pd.read_parquet(signal_b['parquet'])
        
        cols1 = set(get_all_2d_columns(df1))
        cols2 = set(get_all_2d_columns(df2))
        
        common_cols = sorted(list(cols1.intersection(cols2)))

        output_prefix = f"cmp_{signal_a['name']}_vs_{signal_b['name']}"
        output_video = f"videos/{output_prefix}_video.mp4"
        
        
        try:
            sync_path, total_distance = get_dtw_path(df1, df2, common_cols)
            
            plot_debug_dtw(sync_path, df1, df2, total_distance,output_prefix)
            
            errors_data = process_video(
                signal_a['video'], 
                signal_b['video'], 
                df1, 
                df2, 
                sync_path, 
                common_cols, 
                output_video,
                output_prefix
            )
            
            plot_final_analysis(errors_data,output_prefix)
            
            print(f"Sucesso: {output_video} gerado.")
            
        except Exception as e:
            print(f"Erro ao processar par {signal_a['name']} e {signal_b['name']}: {e}")

    print("\nProcessamento de todas as combinações concluído.")