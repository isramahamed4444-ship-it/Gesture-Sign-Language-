import cv2
import numpy as np
import os
import sys

def create_sample_video(filename, text, num_frames=30, width=320, height=240):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(filename, fourcc, 10.0, (width, height))
    
    for i in range(num_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (40, 30, 20)
        cx = int(width / 2 + 50 * np.sin(i * 0.2))
        cy = int(height / 2 + 30 * np.cos(i * 0.2))
        cv2.ellipse(frame, (cx, cy), (40, 60), 15, 0, 360, (80, 150, 210), -1)
        cv2.putText(frame, f"{text} {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        out.write(frame)
        
    out.release()
    print(f"Created {filename}", flush=True)

if __name__ == '__main__':
    gestures = ['Accept', 'Appear', 'Argentina']
    print("Generating sample training videos...", flush=True)
    for g in gestures:
        for i in range(1, 3):
            path = os.path.join('train_videos', g, f'sample_{i:03d}.avi')
            create_sample_video(path, g)
            
    print("Generating sample testing videos...", flush=True)
    for g in gestures:
        for i in range(1, 2):
            path = os.path.join('test_videos', g, f'sample_{i:03d}.avi')
            create_sample_video(path, g)
            
    print("Sample dataset created successfully!", flush=True)
