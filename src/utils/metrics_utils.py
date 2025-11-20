import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

def evaluate_generator(model, generator):
    """Return y_true, y_pred, y_prob for a Keras generator."""
    y_prob = model.predict(generator)
    if y_prob.shape[-1] == 1:
        y_prob = y_prob.ravel()
        y_pred = (y_prob > 0.5).astype(int)
    else:
        y_pred = np.argmax(y_prob, axis=1)

    y_true = generator.classes
    return y_true, y_pred, y_prob

def print_classification_results(y_true, y_pred, target_names=None):
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=target_names))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:\n", cm)
    return cm
