import cv2
import mediapipe as mp
import numpy as np
from torchvision import transforms
from PIL import Image
import sqlite3
import torch

conn = sqlite3.connect('my_database.db')
cur = conn.cursor()


# shortcuts
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

# setup model
landmarker_path = model_path = "face_landmarker.task"
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=landmarker_path),
    running_mode=RunningMode.IMAGE,
    num_faces=1
)


def get_facial_points(img):
    h, w, _ = img.shape

    # create detector
    with FaceLandmarker.create_from_options(options) as detector:
        # convert image to MediaPipe format
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        )

        # detect face landmarks
        result = detector.detect(mp_image)
        keypoints = result.face_landmarks

        return keypoints, h, w

    #returns the keypoints, height and width of image


def align_face(img, keypoints, h, w):
    landmarks = keypoints[0]

    left_eye = (landmarks[33].x * w, landmarks[33].y * h)
    right_eye = (landmarks[263].x * w, landmarks[263].y * h)

    lx, ly = left_eye
    rx, ry = right_eye

    dx = rx - lx
    dy = ry - ly

    angle = np.degrees(np.arctan2(dy, dx))

    cx, cy = (lx + rx) / 2, (ly + ry) / 2

    M = cv2.getRotationMatrix2D((cx, cy), angle, 1)

    aligned = cv2.warpAffine(img, M, (w, h))

    return aligned


def get_min_max_points(keypoints, h, w):
    for face in keypoints:
        # collect all landmark x and y positions
        xs = []
        ys = []

        for lm in face:
            xs.append(int(lm.x * w))
            ys.append(int(lm.y * h))

        # get bounding box coordinates
        x_min = min(xs)
        x_max = max(xs)
        y_min = min(ys)
        y_max = max(ys)

        # optional padding
        padding = 20

        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)

    return x_min, x_max, y_min, y_max

def draw_bounding_box(frame, x_min, y_min, x_max, y_max):
    img = cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
    cv2.imshow('frame', img)

def crop_face(img, x_min, y_min, x_max, y_max):
    cropped_face = img[y_min:y_max, x_min:x_max]
    #image = plt.imshow(cropped_face)
    return cropped_face

transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

def transform_img(img):
    #face = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    face = Image.fromarray(img)
    face = transform(face)
    face = face.unsqueeze(0)
    return face

#this returns an RGB image
def full_transformation(image):
    keypoint, h, w = get_facial_points(image)
    aligned = align_face(image, keypoint, h, w)
    x_min, x_max, y_min, y_max = get_min_max_points(keypoint, h, w)
    cropped_face = crop_face(aligned, x_min, y_min, x_max, y_max)

    face = cv2.cvtColor(cropped_face, cv2.COLOR_BGR2RGB)
    face = Image.fromarray(face)
    face = transform(face)
    face = face.unsqueeze(0)
    return face

def load_face_emb():
    cur.execute("SELECT name, embedding FROM face_embeddings")
    rows = cur.fetchall()

    data = []
    for name, emb_blob in rows:
        my_embedding = np.frombuffer(emb_blob, np.float32)
        data.append((name, my_embedding))

    return data

def get_embedding(data, idx):
    emb = data[idx][1]
    emb = torch.tensor(emb)
    emb = emb.unsqueeze(0)
    return emb