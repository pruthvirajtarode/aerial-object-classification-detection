import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from pathlib import Path

from .config import (
    INPUT_SHAPE,
    EPOCHS,
    LEARNING_RATE,
    TL_MODEL_PATH,
    REPORTS_DIR,
    BATCH_SIZE,
    TRAIN_DIR,
    VALID_DIR,
    TEST_DIR,
    IMG_HEIGHT,
    IMG_WIDTH,
)
from .utils.metrics_utils import evaluate_generator, print_classification_results
from .utils.plotting_utils import plot_training_history, plot_confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def get_generators_tl():
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=(0.8, 1.2),
        fill_mode="nearest",
    )
    valid_test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="binary",
    )
    valid_gen = valid_test_datagen.flow_from_directory(
        VALID_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False,
    )
    test_gen = valid_test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False,
    )
    return train_gen, valid_gen, test_gen

def build_transfer_model(input_shape):
    base_model = EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=input_shape, pooling="avg"
    )
    base_model.trainable = False  # first stage: feature extractor

    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs)
    return model, base_model

def main():
    train_gen, valid_gen, test_gen = get_generators_tl()

    model, base_model = build_transfer_model(INPUT_SHAPE)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    cb_early = callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    cb_ckpt = callbacks.ModelCheckpoint(
        filepath=str(TL_MODEL_PATH),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    )

    history = model.fit(
        train_gen,
        validation_data=valid_gen,
        epochs=EPOCHS,
        callbacks=[cb_early, cb_ckpt],
    )

    plot_training_history(history, REPORTS_DIR / "transfer_learning_stage1")

    # Fine-tune some top layers
    base_model.trainable = True
    for layer in base_model.layers[:-20]:
        layer.trainable = False

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE / 10),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    history_ft = model.fit(
        train_gen,
        validation_data=valid_gen,
        epochs=EPOCHS // 2,
        callbacks=[cb_early, cb_ckpt],
    )

    plot_training_history(history_ft, REPORTS_DIR / "transfer_learning_finetune")

    # Evaluate on test set
    print("\nEvaluating on test set (transfer learning)...")
    y_true, y_pred, _ = evaluate_generator(model, test_gen)
    cm = print_classification_results(y_true, y_pred, target_names=["bird", "drone"])
    plot_confusion_matrix(
        cm,
        ["bird", "drone"],
        REPORTS_DIR / "transfer_learning",
        "Transfer Learning Confusion Matrix",
    )

    print(f"\nBest TL model saved at: {TL_MODEL_PATH}")

if __name__ == "__main__":
    Path(REPORTS_DIR / "transfer_learning").mkdir(parents=True, exist_ok=True)
    main()
