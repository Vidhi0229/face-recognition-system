import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from generator import Generator
from model import build_model, siamese_model, StackLayer, ReduceMeanLayer, ReduceMaxLayer
import numpy as np
from tensorflow.keras.models import load_model

train = Generator("train.csv", batch_size=16, shuffle=True,  augmentation=True)
test  = Generator("test.csv",  batch_size=16, shuffle=False, augmentation=False)

embedding_model = build_model()
model = siamese_model(embedding_model)

model.summary()

def triplet_loss():
    def loss(y_true, embeddings):
        a = embeddings[:, 0, :]
        p = embeddings[:, 1, :]
        n = embeddings[:, 2, :]

        pos_dist = tf.reduce_sum(tf.square(a - p), axis=-1)
        neg_dist = tf.reduce_sum(tf.square(a - n), axis=-1)

        return tf.reduce_mean(tf.math.log1p(tf.exp(pos_dist - neg_dist)))
    return loss


model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss=triplet_loss()
)

class SaveBestEmbedding(tf.keras.callbacks.Callback):
    def __init__(self, embedding_model, filepath):
        super().__init__()
        self.embedding_model = embedding_model
        self.filepath = filepath
        self.best_loss = np.inf

    def on_epoch_end(self, epoch, logs=None):
        val_loss = logs.get("val_loss")

        if val_loss is not None and val_loss < self.best_loss:
            self.best_loss = val_loss
            self.embedding_model.save(self.filepath)
            print(f"\nSaved best embedding model at epoch {epoch+1} (val_loss={val_loss:.4f})")

callbacks = (
    ModelCheckpoint("model.keras", save_best_only=True, monitor="val_loss", verbose=1, mode="min"),
    SaveBestEmbedding(embedding_model, "embedding_model.keras"),
    EarlyStopping(patience=25, monitor="val_loss", mode="min", verbose=1),
    ReduceLROnPlateau(patience=8, factor=0.5, monitor="val_loss", mode="min", verbose=1),
)

# model = load_model(
#     "model.keras",
#     custom_objects={
#         "StackLayer": StackLayer,
#         "ReduceMeanLayer": ReduceMeanLayer,
#         "ReduceMaxLayer": ReduceMaxLayer,
#         "loss": triplet_loss(0.3)
#     },
#     compile=False
# )

history = model.fit(
    train,
    validation_data=test,
    epochs=150,
    callbacks=list(callbacks)
)
