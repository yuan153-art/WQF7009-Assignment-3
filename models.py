import tensorflow as tf

IMAGE_SIZE = (224, 224)
SEED = 33

LAST_CONV_LAYERS = {
    "cnn": "cnn_conv_4",
    "vgg16": "block5_conv3",
    "mobilenetv2": "out_relu",
}


def preprocess_tensor(images, model_name):
    images = tf.cast(images, tf.float32)
    if model_name == "vgg16":
        return tf.keras.applications.vgg16.preprocess_input(images)
    if model_name == "mobilenetv2":
        return tf.keras.applications.mobilenet_v2.preprocess_input(images)
    if model_name == "cnn":
        return images / 255.0
    raise ValueError(f"Unknown model name: {model_name}")


def build_augmentation_pipeline(seed=SEED):
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(0.025, fill_mode="constant", fill_value=0.0, seed=seed),
            tf.keras.layers.RandomTranslation(0.05, 0.05, fill_mode="constant", fill_value=0.0, seed=seed + 1),
            tf.keras.layers.RandomZoom(0.05, fill_mode="constant", fill_value=0.0, seed=seed + 2),
        ],
        name="train_augmentation",
    )


def build_model(model_name, learning_rate=None):
    if model_name == "cnn":
        inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="input_image")
        x = inputs
        for idx, filters in enumerate((32, 64, 128, 128), start=1):
            x = tf.keras.layers.Conv2D(
                filters, 3, padding="same", activation="relu", name=f"cnn_conv_{idx}"
            )(x)
            if idx < 4:
                x = tf.keras.layers.MaxPooling2D(name=f"cnn_pool_{idx}")(x)
        lr = 5e-4 if learning_rate is None else learning_rate
    elif model_name == "vgg16":
        backbone = tf.keras.applications.VGG16(
            include_top=False, weights="imagenet", input_shape=(*IMAGE_SIZE, 3)
        )
        for layer in backbone.layers[:-4]:
            layer.trainable = False
        inputs = backbone.input
        x = backbone.output
        lr = 1e-4 if learning_rate is None else learning_rate
    elif model_name == "mobilenetv2":
        backbone = tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_shape=(*IMAGE_SIZE, 3)
        )
        for layer in backbone.layers[:-20]:
            layer.trainable = False
        for layer in backbone.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        inputs = backbone.input
        x = backbone.output
        lr = 1e-4 if learning_rate is None else learning_rate
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="head_dense")(x)
    logits = tf.keras.layers.Dense(1, activation=None, name="logits")(x)
    probs = tf.keras.layers.Activation("sigmoid", name="prob")(logits)

    model = tf.keras.Model(inputs=inputs, outputs=probs, name=model_name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model
