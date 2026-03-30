def train_model(model, train_data, val_data, epochs, batch_size, callbacks):
    import numpy as np

    model.compile(
        optimizer="adam",
        loss={"ctc": lambda y_true, y_pred: y_pred}
    )

    num_train = len(train_data["images"])
    num_val = len(val_data["images"])

    print(f"🚀  Training Math OCR model ({num_train} train / {num_val} val) …\n")

    history = model.fit(
        x=[
            train_data["images"],
            train_data["labels"],
            train_data["input_lengths"],
            train_data["label_lengths"],
        ],
        y=np.zeros(num_train),
        validation_data=(
            [
                val_data["images"],
                val_data["labels"],
                val_data["input_lengths"],
                val_data["label_lengths"],
            ],
            np.zeros(num_val),
        ),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    return model, history
