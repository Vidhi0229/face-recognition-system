import os
import numpy as np
import cv2
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.models import load_model

from model import ReduceMeanLayer, ReduceMaxLayer, StackLayer


DB_PATH = "/home/vidhi/face-recognition-system/data"
THRESHOLD = 0.5
IMG_SIZE = 128


embedding_model = load_model(
    "embedding_model.keras",
    custom_objects={
        "ReduceMeanLayer": ReduceMeanLayer,
        "ReduceMaxLayer": ReduceMaxLayer
    },
    compile=False,
    safe_mode=False
)

print("[INFO] Model loaded")


def preprocess(img_path):
    img = cv2.imread(img_path)

    if img is None:
        raise ValueError(f"[ERROR] Image not found: {img_path}")

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    return img


def get_embedding(img):
    img = np.expand_dims(img, axis=0)
    emb = embedding_model.predict(img, verbose=0)[0]
    return emb


def build_database(folder_path):
    database = {}

    for person in os.listdir(folder_path):
        person_path = os.path.join(folder_path, person)

        if not os.path.isdir(person_path):
            continue

        embeddings = []

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)

            try:
                img = preprocess(img_path)
                emb = get_embedding(img)
                embeddings.append(emb)
            except:
                continue

        if len(embeddings) > 0:
            database[person] = embeddings

    print(f"[INFO] Loaded {len(database)} identities from folder")
    return database


def find_match(embedding, database):
    best_score = -1
    best_person = None

    for person, embeddings in database.items():
        centroid = np.mean(embeddings, axis=0)

        score = cosine_similarity([embedding], [centroid])[0][0]

        if score > best_score:
            best_score = score
            best_person = person

    return best_person, best_score


def add_person(folder_path, img_path):
    existing = [d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d))]
    new_id = f"person_{len(existing) + 1}"

    person_dir = os.path.join(folder_path, new_id)
    os.makedirs(person_dir, exist_ok=True)

    filename = os.path.basename(img_path)
    save_path = os.path.join(person_dir, filename)

    img = cv2.imread(img_path)
    cv2.imwrite(save_path, img)

    return new_id


def infer(img_path):

    # Build database fresh each time (simple but correct)
    database = build_database(DB_PATH)

    # Get embedding
    img = preprocess(img_path)
    emb = get_embedding(img)

    if len(database) == 0:
        person = add_person(DB_PATH, img_path)
        print(f"[NEW] First person added: {person}")
        return

    person, score = find_match(emb, database)

    if score > THRESHOLD:
        print(f"[MATCH] {person} (score: {score:.3f})")
    else:
        person = add_person(DB_PATH, img_path)
        print(f"[NEW] New person created: {person}")


if __name__ == "__main__":

    test_image = "/home/vidhi/face-recognition-system/IMG_20221024_204959.jpg"

    infer(test_image)