import tensorflow as tf

def build_cnn(input_shape=(224, 224, 1), dropout=0.35, filters=(32, 64, 128)):
    inputs = tf.keras.Input(shape=input_shape, name="xray")
    x = inputs
    for index, count in enumerate(filters):
        x = tf.keras.layers.Conv2D(count, 3, padding="same", use_bias=False,
                                   name=f"conv_{index+1}")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.Conv2D(count, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(dropout / 2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    return tf.keras.Model(inputs, tf.keras.layers.Dense(1, activation="sigmoid")(x),
                          name="custom_cnn")

def build_vgg16(input_shape=(224, 224, 1), dropout=0.4):
    inputs = tf.keras.Input(shape=input_shape, name="xray_grayscale")
    x = tf.keras.layers.Concatenate()([inputs, inputs, inputs])
    x = tf.keras.layers.Rescaling(255.0, name="scale_to_255")(x)
    x = tf.keras.applications.vgg16.preprocess_input(x)
    backbone = tf.keras.applications.VGG16(include_top=False, weights="imagenet",
                                           input_shape=(224, 224, 3))
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    return tf.keras.Model(inputs, tf.keras.layers.Dense(1, activation="sigmoid")(x),
                          name="vgg16_transfer")
