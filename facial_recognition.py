import cv2
from facial_transformations import full_transformation, get_facial_points, get_min_max_points, draw_bounding_box, load_face_emb
from facenet_pytorch import InceptionResnetV1
import torch
import torch.nn.functional as F
import time
import requests

url = 'http://127.0.0.1:8000/log'

last_log_time = 0
log_cooldown = 30
def should_log():
    global last_log_time
    if time.time() - last_log_time > log_cooldown:
        last_log_time = time.time()
        return True
    return False

embs = []
names = []
names_emb = load_face_emb()

for idx, item in enumerate(names_emb):
    emb = names_emb[idx][1]
    emb = emb.reshape(1, 512)
    emb = torch.from_numpy(emb)
    embs.append(emb)
    names.append(names_emb[idx][0])


cap = cv2.VideoCapture(0)
model = InceptionResnetV1(pretrained='vggface2').eval()

frame_count = 0
while True:
    frame_count += 1
    ret, frame = cap.read()
    keypoint, h, w = get_facial_points(frame)

    if frame_count % 20 == 0:
        if len(keypoint) > 0:
            x_min, x_max, y_min, y_max = get_min_max_points(keypoint, h, w)
            transformed_frame = full_transformation(frame)

            with torch.no_grad():
                pred = model(transformed_frame)

            access = False
            for i in range(len(embs)):
                simm = F.cosine_similarity(pred, embs[i])
                mask = simm > 0.7
                if mask:
                    name = names[i]
                    confidence = simm.item()
                    decision = 'granted'

                    if should_log():
                        log_data = {
                            'name' : name,
                            'confidence' : confidence,
                            'decision' : decision,
                        }

                        response = requests.post(url, json=log_data)
                        print(response.json())

                    draw_bounding_box(frame, x_min, y_min, x_max, y_max)
                    access = True
            if not access:
                if should_log():
                    log_data = {
                        'name': 'unknown',
                        'confidence': 0.0,
                        'decision': 'not granted',
                    }

                    response = requests.post(url, json=log_data)
                    print(response.json())

    else:
        cv2.imshow('frame', frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()