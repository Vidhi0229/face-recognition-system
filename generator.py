
import pandas as pd
import numpy as np
import cv2
import random
from collections import defaultdict
import tensorflow as tf
from tensorflow.keras.utils import Sequence

IMG_SIZE = 128

def augment_image(img):
    img = img.astype(np.float32)

    # Brightness
    if random.random() < 0.2:
        img *= random.uniform(0.5, 1.3)

    # Contrast
    if random.random() < 0.2:
        mean = np.mean(img)
        img = (img - mean) * random.uniform(0.2, 1.3) + mean

    # Blur
    if random.random() < 0.2:
        img = cv2.GaussianBlur(img, (3, 3), 0)

    # Horizontal flip (VERY important for faces)
    if random.random() < 0.2:
        img = cv2.flip(img, 1)

    if random.random() < 0.3:
        angle = random.uniform(-5, 5)
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)


class Generator(Sequence):
    def __init__(self, csv_file, batch_size=16, shuffle=True, augmentation=False, steps_per_epoch=None, **kwargs):
        super().__init__(**kwargs)

        self.df = pd.read_csv(csv_file)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.use_augmentation = augmentation

        self.label_to_images = defaultdict(list)
        for _, row in self.df.iterrows():
            self.label_to_images[row["label"]].append(row["image_path"])

        self.label_to_images = {
            k: v for k, v in self.label_to_images.items() if len(v) >= 2
        }

        self.labels = list(self.label_to_images.keys())
        self.indices = np.arange(len(self.labels))
        
        self._natural_len = int(np.ceil(len(self.labels) / self.batch_size))
        self.steps_per_epoch = self._natural_len * 5

        self.on_epoch_end()
        print(f"[INFO] Loaded {len(self.labels)} identities | steps/epoch: {self.steps_per_epoch}")

    def __len__(self):
        return self.steps_per_epoch

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    def _load_image(self, path):
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        if self.use_augmentation:
            img = augment_image(img)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img.astype("float32") / 255.0
    
    def __getitem__(self, idx):
        anchors, positives, negatives = [], [], []
    
        batch_labels = random.choices(self.labels, k=self.batch_size)

        for label in batch_labels:
            imgs = self.label_to_images[label]

            if len(imgs) < 2:
                continue

            # Generate multiple (anchor, positive) pairs per identity
            num_pairs = min(3, len(imgs))   # try 3–5 if GPU allows

            for _ in range(num_pairs):
                anchor_path, positive_path = random.sample(imgs, 2)

                # Better negative sampling
                neg_label = label
                while neg_label == label:
                    neg_label = random.choice(self.labels)

                negative_path = random.choice(self.label_to_images[neg_label])

                anchors.append(self._load_image(anchor_path))
                positives.append(self._load_image(positive_path))
                negatives.append(self._load_image(negative_path))

        return (
            (
                np.array(anchors, dtype="float32"),
                np.array(positives, dtype="float32"),
                np.array(negatives, dtype="float32"),
            ),
            np.zeros(len(anchors), dtype="float32"),
        )
