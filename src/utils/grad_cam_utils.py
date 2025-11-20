import numpy as np
import tensorflow as tf
import cv2
from tensorflow.keras.preprocessing import image


def get_last_conv_layer(model):
    """
    Automatically finds the last Conv2D layer in the model.
    Works for transfer learning models + custom CNN models.
    """
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("❌ No Conv2D layer found in the model. Grad-CAM cannot be applied.")


def compute_gradcam(model, img_array, class_index=None):
    """
    Computes Grad-CAM heatmap.
    """

    # Find last convolutional layer
    try:
        last_conv_layer_name = get_last_conv_layer(model)
    except Exception as e:
        print(e)
        return None

    last_conv_layer = model.get_layer(last_conv_layer_name)

    # Build the model that maps input -> activations -> predictions
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [last_conv_layer.output, model.output]
    )

    # Compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if class_index is None:
            class_index = tf.argmax(predictions[0])
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)

    # Mean of gradients → importance of each channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(pooled_grads * conv_outputs, axis=-1)

    # Normalize heatmap
    heatmap = np.maximum(heatmap, 0) /
