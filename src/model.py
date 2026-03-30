import tensorflow as tf
from tensorflow.keras import layers, models, backend as K


def ctc_lambda_func(args):
    y_pred, labels, input_length, label_length = args
    return K.ctc_batch_cost(labels, y_pred, input_length, label_length)


def build_model(img_height, img_width, num_chars):
    num_classes = num_chars + 1

    input_img    = layers.Input(shape=(img_height, img_width, 1), name="image")
    labels       = layers.Input(shape=(None,), dtype="float32", name="label")
    input_length = layers.Input(shape=(1,), dtype="int64", name="input_length")
    label_length = layers.Input(shape=(1,), dtype="int64", name="label_length")

    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv1")(input_img)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool1")(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool2")(x)

    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.MaxPooling2D(pool_size=(2, 1), name="pool3")(x)

    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv4")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.MaxPooling2D(pool_size=(2, 1), name="pool4")(x)

    x = layers.Permute((2, 1, 3), name="permute")(x)
    target_w = img_width // 4
    target_h = img_height // 16
    x = layers.Reshape((target_w, target_h * 128), name="reshape")(x)

    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True), name="blstm1")(x)
    x = layers.Dropout(0.3, name="dropout1")(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True), name="blstm2")(x)
    x = layers.Dropout(0.3, name="dropout2")(x)

    y_pred = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    ctc_loss = layers.Lambda(
        ctc_lambda_func, output_shape=(1,), name="ctc"
    )([y_pred, labels, input_length, label_length])

    training_model = models.Model(
        inputs=[input_img, labels, input_length, label_length],
        outputs=ctc_loss,
        name="math_ocr_training"
    )

    prediction_model = models.Model(
        inputs=input_img,
        outputs=y_pred,
        name="math_ocr_predict"
    )

    return training_model, prediction_model
