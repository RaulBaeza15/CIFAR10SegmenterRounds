# CIFAR10ClasificatorRounds.py
import os
import argparse
from datetime import datetime
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import pandas as pd

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# -------------------------------
# Load CIFAR-10 dataset
# -------------------------------
def load_cifar10_data():
    (train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.cifar10.load_data()
    return train_images / 255.0, train_labels, test_images / 255.0, test_labels

# -------------------------------
# Save image grid
# -------------------------------
def save_image_grid(images, true_labels, pred_labels=None, save_path=None, grid_size=5, title=""):
    plt.figure(figsize=(10,10))
    for i in range(min(grid_size*grid_size, len(images))):
        plt.subplot(grid_size, grid_size, i+1)
        plt.imshow(images[i])
        if pred_labels is not None:
            plt.title(f"T:{CLASS_NAMES[true_labels[i][0]]}\nP:{CLASS_NAMES[pred_labels[i]]}", fontsize=8)
        else:
            plt.title(CLASS_NAMES[true_labels[i][0]], fontsize=8)
        plt.axis('off')
    plt.suptitle(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close()

# -------------------------------
# Build CNN model
# -------------------------------
def build_cnn_model():
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(32,32,3)),
        tf.keras.layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D((2,2)),
        tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D((2,2)),
        tf.keras.layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# -------------------------------
# Custom callback for validation grid
# -------------------------------
class ValidationGridCallback(tf.keras.callbacks.Callback):
    def __init__(self, val_images, val_labels, save_dir):
        super().__init__()
        self.val_images = val_images
        self.val_labels = val_labels
        self.save_dir = save_dir

    def on_epoch_end(self, epoch, logs=None):
        preds = np.argmax(self.model.predict(self.val_images, verbose=0), axis=1)
        grid_path = os.path.join(self.save_dir, f"val_grid_epoch_{epoch+1:02d}.png")
        title = f"Validation Grid - Epoch {epoch+1}"
        save_image_grid(self.val_images, self.val_labels, preds, grid_path, title=title)

# -------------------------------
# Train model
# -------------------------------
def train_model(model, train_images, train_labels, test_images, test_labels, round_dir, epochs=10, batch_size=64):
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )
    datagen.fit(train_images)

    checkpoint_path = os.path.join(round_dir, "checkpoints", "cp-{epoch:02d}.weights.h5")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(checkpoint_path, save_weights_only=True, verbose=1)

    val_grid_cb = ValidationGridCallback(test_images, test_labels, os.path.join(round_dir, "images"))

    history = model.fit(
        datagen.flow(train_images, train_labels, batch_size=batch_size),
        epochs=epochs,
        validation_data=(test_images, test_labels),
        callbacks=[checkpoint_cb, val_grid_cb]
    )
    return history

# -------------------------------
# Save training results
# -------------------------------
def save_training_results(model, history, test_images, test_labels, round_dir):
    # Crear carpetas necesarias
    os.makedirs(os.path.join(round_dir, "results"), exist_ok=True)
    os.makedirs(os.path.join(round_dir, "images"), exist_ok=True)

    # Guardar el modelo
    model_path = os.path.join(round_dir, "saved_model", "cifar10_classifier.keras")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)

    # Guardar historial de entrenamiento como CSV
    df_history = pd.DataFrame(history.history)
    df_history.index += 1
    df_history.to_csv(os.path.join(round_dir, "results", "training_history.csv"), index_label="Epoch")

    # Generar y guardar gráficas de accuracy y loss
    plt.figure(figsize=(12, 5))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    if 'val_accuracy' in history.history:
        plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Guardar imagen de las gráficas
    plot_path = os.path.join(round_dir, "results", "training_plots.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    # Matriz de confusión
    preds = np.argmax(model.predict(test_images, verbose=0), axis=1)
    cm = confusion_matrix(test_labels, preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)
    plt.figure(figsize=(10, 10))
    disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
    plt.title("Confusion Matrix - Rows=True Label, Columns=Predicted")
    plt.savefig(os.path.join(round_dir, "results", "confusion_matrix.png"))
    plt.close()

    # Guardar matriz de confusión como CSV
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        os.path.join(round_dir, "results", "confusion_matrix.csv")
    )
# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CIFAR-10 classifier per round")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    # --- Carpetas del round ---
    round_dir = os.path.join(args.output_dir, f"round_{args.round:02d}")
    classifier_dir = os.path.join(round_dir, "classifier")
    os.makedirs(classifier_dir, exist_ok=True)
    os.makedirs(os.path.join(classifier_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(classifier_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(classifier_dir, "results"), exist_ok=True)
    os.makedirs(os.path.join(classifier_dir, "saved_model"), exist_ok=True)

    train_images, train_labels, test_images, test_labels = load_cifar10_data()

    # Cargar modelo previo si existe
    prev_round_dir = os.path.join(args.output_dir, f"round_{args.round-1:02d}", "classifier")
    model_path = os.path.join(prev_round_dir, "saved_model", "cifar10_classifier.keras")
    if os.path.exists(model_path):
        print(f"Loading model from previous round: {model_path}")
        classifier_model = tf.keras.models.load_model(model_path)
    else:
        classifier_model = build_cnn_model()

    history = train_model(classifier_model, train_images, train_labels, test_images, test_labels, classifier_dir, epochs=args.epochs)
    save_training_results(classifier_model, history, test_images, test_labels, classifier_dir)
    print(f"Round {args.round} completed. Results saved in {classifier_dir}")

