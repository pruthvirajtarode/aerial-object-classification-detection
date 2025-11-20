import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from pathlib import Path

from .config import (
    INPUT_SHAPE,
    EPOCHS,
    LEARNING_RATE,
    CUSTOM_MODEL_PATH,
    REPORTS_DIR,
)
from .dataset import get_data_generators
from .utils.metrics_utils import evaluate_generator, print_classification_results
from .utils.plotting_utils import plot_training_history, plot_confusion_matrix

def build_custom_cnn(input_shape):
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    return model

def main():
    train_gen, valid_gen, test_gen = get_data_generators()

    model = build_custom_cnn(INPUT_SHAPE)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    cb_early = callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    cb_ckpt = callbacks.ModelCheckpoint(
        filepath=str(CUSTOM_MODEL_PATH),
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

    plot_training_history(history, REPORTS_DIR / "custom_cnn")

    # Evaluate on test set
    print("\nEvaluating on test set...")
    y_true, y_pred, _ = evaluate_generator(model, test_gen)
    cm = print_classification_results(y_true, y_pred, target_names=["bird", "drone"])
    plot_confusion_matrix(
        cm, ["bird", "drone"], REPORTS_DIR / "custom_cnn", "Custom CNN Confusion Matrix"
    )

    print(f"\nBest model saved at: {CUSTOM_MODEL_PATH}")

if __name__ == "__main__":
    Path(REPORTS_DIR / "custom_cnn").mkdir(parents=True, exist_ok=True)
    main()
