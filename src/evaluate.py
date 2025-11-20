import tensorflow as tf
from pathlib import Path

from .config import BEST_OVERALL_MODEL_PATH, REPORTS_DIR
from .dataset import get_data_generators
from .utils.metrics_utils import evaluate_generator, print_classification_results
from .utils.plotting_utils import plot_confusion_matrix

def main():
    _, _, test_gen = get_data_generators()
    print(f"Loading model from: {BEST_OVERALL_MODEL_PATH}")
    model = tf.keras.models.load_model(BEST_OVERALL_MODEL_PATH)

    y_true, y_pred, _ = evaluate_generator(model, test_gen)
    cm = print_classification_results(y_true, y_pred, target_names=["bird", "drone"])
    plot_confusion_matrix(
        cm, ["bird", "drone"], REPORTS_DIR / "best_overall", "Best Model Confusion Matrix"
    )

if __name__ == "__main__":
    Path(REPORTS_DIR / "best_overall").mkdir(parents=True, exist_ok=True)
    main()
