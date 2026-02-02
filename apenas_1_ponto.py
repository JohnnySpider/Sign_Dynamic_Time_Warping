import cv2
import pandas as pd
import numpy as np
import os
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean

# --- Configuration ---
VIDEO_1_PATH = 'videos/bom_dia_1.mp4'
VIDEO_2_PATH = 'videos/bom_dia_2.mp4'
OUTPUT_VIDEO_PATH = 'dtw_scored_comparison.mp4'
PARQUET_1 = 'parquets/bom_dia_1.parquet'
PARQUET_2 = 'parquets/bom_dia_2.parquet'
TARGET_COLS = ['hand0_9_x', 'hand0_9_y', 'hand0_9_z']

def get_dtw_path(df1, df2):
    s1 = df1[TARGET_COLS].ffill().bfill().values
    s2 = df2[TARGET_COLS].ffill().bfill().values
    print("Computing alignment path...")
    distance, path = fastdtw(s1, s2, dist=euclidean)
    return path, distance

def generate_scored_video(vid1_path, vid2_path, df1, df2, path, output_path):
    cap1, cap2 = cv2.VideoCapture(vid1_path), cv2.VideoCapture(vid2_path)
    width = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap1.get(cv2.CAP_PROP_FPS))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width * 2, height))
    
    # Load frames into memory
    frames1, frames2 = [], []
    while True:
        ret, f = cap1.read()
        if not ret: break
        frames1.append(f)
    while True:
        ret, f = cap2.read()
        if not ret: break
        frames2.append(f)

    print("Generating video with similarity scoring...")
    for idx1, idx2 in path:
        f1 = frames1[min(idx1, len(frames1)-1)].copy()
        f2 = frames2[min(idx2, len(frames2)-1)].copy()

        # Calculate current Euclidean distance for this pair
        p1 = df1.loc[idx1, TARGET_COLS].values
        p2 = df2.loc[idx2, TARGET_COLS].values
        
        # We handle NaNs by setting distance to a 'high' value if hand is lost
        current_dist = euclidean(p1, p2) if not (np.isnan(p1).any() or np.isnan(p2).any()) else 1.0
        
        # Convert distance to a similarity score (0 to 100)
        # 0.0 distance = 100% similarity, 0.5+ distance = 0% similarity (thresholding)
        score = max(0, 100 - (current_dist * 200)) 
        color = (0, int(255 * (score/100)), int(255 * (1 - score/100))) # BGR: Transitions Green -> Red

        # Draw Points
        for f, row, dot_color in [(f1, df1.iloc[idx1], (0, 255, 0)), (f2, df2.iloc[idx2], (0, 0, 255))]:
            if not pd.isna(row['hand0_9_x']):
                cv2.circle(f, (int(row['hand0_9_x']*width), int(row['hand0_9_y']*height)), 10, dot_color, -1)

        # Merge and UI
        merged = np.hstack((f1, cv2.resize(f2, (width, height))))
        
        # Draw Similarity Bar
        bar_x, bar_y, bar_w, bar_h = width - 100, 100, 200, 30
        cv2.rectangle(merged, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
        cv2.rectangle(merged, (bar_x, bar_y), (bar_x + int(bar_w * (score/100)), bar_y + bar_h), color, -1)
        
        cv2.putText(merged, f"Match: {int(score)}%", (bar_x + 40, bar_y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        out.write(merged)

    cap1.release(); cap2.release(); out.release()
    print(f"Comparison finished: {output_path}")

if __name__ == "__main__":
    if os.path.exists(PARQUET_1) and os.path.exists(PARQUET_2):
        d1, d2 = pd.read_parquet(PARQUET_1), pd.read_parquet(PARQUET_2)
        sync_path, total_dist = get_dtw_path(d1, d2)
        generate_scored_video(VIDEO_1_PATH, VIDEO_2_PATH, d1, d2, sync_path, OUTPUT_VIDEO_PATH)