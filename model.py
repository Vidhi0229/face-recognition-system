import tensorflow as tf
from tensorflow.keras import layers, Model

from tensorflow.keras.layers import UnitNormalization

def seBlock(input, channels, reduction=16):

    x = layers.GlobalAveragePooling2D()(input)
    x = layers.Dense(max(channels // reduction, 4))(x)
    x = layers.PReLU()(x)
    x = layers.Dense(channels, activation="sigmoid")(x)
    x = layers.Reshape((1, 1, channels))(x)

    return layers.multiply([input, x])

def dw_sep_block(input, out_channels, stride=1):
    x = layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False)(input)
    x = layers.BatchNormalization()(x)
    x = layers.PReLU(shared_axes=[1,2])(x)
    x = layers.Conv2D(out_channels, 1, use_bias=False)(x)  # pointwise
    x = layers.BatchNormalization()(x)
    return x

def resBlockSE(input, in_channels, out_channels, stride=1):
    x = dw_sep_block(input, out_channels, stride)
    x = seBlock(x, out_channels)

    if stride != 1 or in_channels != out_channels:
        shortcut = layers.Conv2D(out_channels, 1, strides=stride, use_bias=False)(input)
        shortcut = layers.BatchNormalization()(shortcut)
    else:
        shortcut = input

    x = layers.add([x, shortcut])
    return layers.PReLU(shared_axes=[1,2])(x)

def ChannelAttention(input, channels, reduction=16):

    avg = layers.GlobalAveragePooling2D()(input)
    max_ = layers.GlobalMaxPooling2D()(input)

    shared_dense1 = layers.Dense(max(channels // reduction, 4), activation="relu")
    shared_dense2 = layers.Dense(channels)

    avg = shared_dense2(shared_dense1(avg))
    max_ = shared_dense2(shared_dense1(max_))

    x = layers.Add()([avg, max_])
    x = layers.Activation("sigmoid")(x)
    x = layers.Reshape((1, 1, channels))(x)

    return layers.multiply([input, x])


class ReduceMeanLayer(tf.keras.layers.Layer):
    def call(self, inputs):
        return tf.reduce_mean(inputs, axis=-1, keepdims=True)


class ReduceMaxLayer(tf.keras.layers.Layer):
    def call(self, inputs):
        return tf.reduce_max(inputs, axis=-1, keepdims=True)

def spatial_attention(input):

    avg = ReduceMeanLayer()(input)
    max_ = ReduceMaxLayer()(input)

    x = layers.Concatenate(axis=-1)([avg, max_])
    x = layers.Conv2D(1, 7, padding="same", use_bias=False)(x)
    x = layers.Activation("sigmoid")(x)

    return layers.multiply([input, x])


def cbam(input, channels):
    x = ChannelAttention(input, channels)
    return spatial_attention(x)


def build_model(input_shape=(128, 128, 3), embedding_dim=128):

    inputs = layers.Input(shape=input_shape)

    # Stem
    x = layers.Conv2D(8, 3, strides=2, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.PReLU(shared_axes=[1, 2])(x)

    x = layers.Conv2D(16, 3, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.PReLU(shared_axes=[1, 2])(x)

    # Stage 1 — 8ch
    x = resBlockSE(x, 16, 16)

    # Stage 2 — 16ch
    x = resBlockSE(x, 16, 32, stride=2)
    x = resBlockSE(x, 32, 32)

    # Stage 3 — 32ch
    x = resBlockSE(x, 32, 64, stride=2)

    # Stage 4 — 64ch
    x = resBlockSE(x, 64, 128, stride=2)
    x = cbam(x, 128)
    # Bottleneck
    x = layers.DepthwiseConv2D(7, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.PReLU(shared_axes=[1,2])(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(embedding_dim, use_bias=False)(x)
    x = layers.Dropout(0.3)(x) 
    x = layers.BatchNormalization()(x)

    
    outputs = UnitNormalization(axis=-1)(x)
    
    return Model(inputs, outputs, name="FaceEmbeddingModel")


class StackLayer(tf.keras.layers.Layer):
    def call(self, inputs):
        return tf.stack(inputs, axis=1)

def siamese_model(embedding_model, input_shape=(128,128,3)):

    anchor = tf.keras.layers.Input(input_shape, name="anchor")
    positive = tf.keras.layers.Input(input_shape, name="positive")
    negative = tf.keras.layers.Input(input_shape, name="negative")

    a = embedding_model(anchor)
    p = embedding_model(positive)
    n = embedding_model(negative)

    output = StackLayer()([a, p, n])

    return tf.keras.Model([anchor, positive, negative], output)



embedding_model = build_model()
model = siamese_model(embedding_model)

# model.summary()
