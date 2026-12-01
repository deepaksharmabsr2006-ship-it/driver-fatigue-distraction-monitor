import cv2, numpy as np, os

project_root = os.getcwd()
out_dir = os.path.join(project_root, 'data', 'raw', 'demo')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'demo_video.mp4')

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
writer = cv2.VideoWriter(out_path, fourcc, 30.0, (640, 480))
for i in range(150):  # 5 seconds @30fps
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    x = int(200 + 100 * np.sin(2 * np.pi * i / 150))
    cv2.rectangle(frame, (x, 150), (x+100, 350), (0, 255, 0), -1)
    writer.write(frame)
writer.release()
print('Demo video written to', out_path)
