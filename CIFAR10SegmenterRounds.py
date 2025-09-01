import os
import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
from skimage import measure

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def load_cifar10_data():
    (train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.cifar10.load_data()
    return train_images / 255.0, train_labels, test_images / 255.0, test_labels

def save_segmenter_grid(images, masks, recrops, class_preds_before, class_preds_after, save_path, grid_size=4, title=""):
    plt.figure(figsize=(16, 16))
    n_images = min(len(images), grid_size * grid_size)

    for i in range(n_images):
        ax1 = plt.subplot(grid_size, grid_size * 3, i * 3 + 1)
        ax1.imshow(images[i])
        ax1.set_title("Original", fontsize=10, fontweight='bold')
        ax1.axis('off')

        ax2 = plt.subplot(grid_size, grid_size * 3, i * 3 + 2)
        mask = masks[i].squeeze()
        ax2.imshow(mask, cmap='magma')
        contours = measure.find_contours(mask, level=0.5)
        for contour in contours:
            ax2.plot(contour[:, 1], contour[:, 0], linewidth=1.5, color='white')
        ax2.set_title("Mask", fontsize=10, fontweight='bold')
        ax2.axis('off')

        ax3 = plt.subplot(grid_size, grid_size * 3, i * 3 + 3)
        ax3.imshow(recrops[i])
        before = CLASS_NAMES[class_preds_before[i]]
        after = CLASS_NAMES[class_preds_after[i]]
        ax3.set_title(f"Before: {before}\nAfter: {after}", fontsize=10, fontweight='bold')
        ax3.axis('off')

    plt.suptitle(title, fontsize=14, fontweight='bold', color='navy')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def build_mini_unet(input_shape=(32,32,3)):
    inputs = tf.keras.Input(shape=input_shape)
    # Encoder
    c1 = tf.keras.layers.Conv2D(32,3,activation='relu',padding='same')(inputs)
    p1 = tf.keras.layers.MaxPooling2D(2)(c1)
    c2 = tf.keras.layers.Conv2D(64,3,activation='relu',padding='same')(p1)
    # Bottleneck
    b = tf.keras.layers.Conv2D(128,3,activation='relu',padding='same')(c2)
    # Decoder
    u1 = tf.keras.layers.UpSampling2D(2)(b)
    concat1 = tf.keras.layers.Concatenate()([u1, c1])
    c3 = tf.keras.layers.Conv2D(64,3,activation='relu',padding='same')(concat1)
    outputs = tf.keras.layers.Conv2D(1,1,activation='sigmoid')(c3)
    return tf.keras.Model(inputs, outputs)

class SegmenterValidationCallback(tf.keras.callbacks.Callback):
    def __init__(self, val_images, classifier_model, save_dir, num_images=16):
        super().__init__()
        self.val_images = val_images
        self.classifier_model = classifier_model
        self.save_dir = save_dir
        self.num_images = num_images

    def on_epoch_end(self, epoch, logs=None):
        masks = self.model.predict(self.val_images[:self.num_images])
        masks = np.clip(masks,0,1)
        recrops = self.val_images[:self.num_images] * masks
        class_preds_before = np.argmax(self.classifier_model.predict(self.val_images[:self.num_images], verbose=0), axis=1)
        class_preds_after = np.argmax(self.classifier_model.predict(recrops, verbose=0), axis=1)
        grid_path = os.path.join(self.save_dir, f"val_grid_epoch_{epoch+1:02d}.png")
        title = f"Segmenter Validation Grid - Epoch {epoch+1}"
        save_segmenter_grid(self.val_images[:self.num_images], masks, recrops, class_preds_before, class_preds_after, grid_path)

def segmenter_loss_binary(classifier_model, lambda1=0.9, lambda2=0.1):
    def loss_fn(y_true, y_pred):
        mask = y_pred  # soft binarization
        cropped = mask * y_true
        clf_pred = classifier_model(cropped)
        clf_labels = tf.argmax(classifier_model(y_true), axis=1)
        clf_loss = tf.keras.losses.sparse_categorical_crossentropy(clf_labels, clf_pred)
        size_penalty = lambda1 * tf.reduce_mean(tf.reduce_sum(mask, axis=[1,2,3]) / (32*32))
        regularization = lambda2 * tf.reduce_mean(1.0 / (tf.reduce_sum(mask, axis=[1,2,3]) + 1e-6))
        return clf_loss + size_penalty + regularization
    return loss_fn

def train_segmenter(model, classifier_model, train_images, train_labels, test_images, test_labels, round_dir, epochs=10, batch_size=64):
    checkpoint_path = os.path.join(round_dir, "checkpoints", "cp-{epoch:02d}.weights.h5")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(checkpoint_path, save_weights_only=True, verbose=1)
    val_grid_cb = SegmenterValidationCallback(test_images, classifier_model, os.path.join(round_dir, "segmenter_images"))
    model.compile(optimizer='adam', loss=segmenter_loss_binary(classifier_model))
    history = model.fit(
        train_images, train_images,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[checkpoint_cb, val_grid_cb]
    )
    return history

def save_segmenter_results(model, history, round_dir):
    os.makedirs(os.path.join(round_dir, "segmenter_results"), exist_ok=True)
    os.makedirs(os.path.join(round_dir, "segmenter_images"), exist_ok=True)
    
    # Guardar modelo
    model_path = os.path.join(round_dir, "segmenter_model.keras")
    model.save(model_path, include_optimizer=False)
    
    # Guardar CSV con historial
    df_history = pd.DataFrame(history.history)
    df_history.index += 1
    csv_path = os.path.join(round_dir, "segmenter_results", "training_history.csv")
    df_history.to_csv(csv_path, index_label="Epoch")
    
    # Generar diagrama de pérdidas
    plt.figure(figsize=(8,6))
    for key in df_history.keys():
        plt.plot(df_history.index, df_history[key], label=key)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Segmenter Training Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(round_dir, "segmenter_results", "training_loss.png"), dpi=300)
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CIFAR-10 segmenter per round")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--classifier_model_path", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    round_dir = os.path.join(args.output_dir, f"round_{args.round:02d}", "segmenter")
    os.makedirs(round_dir, exist_ok=True)
    os.makedirs(os.path.join(round_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(round_dir, "segmenter_images"), exist_ok=True)
    os.makedirs(os.path.join(round_dir, "segmenter_results"), exist_ok=True)

    train_images, train_labels, test_images, test_labels = load_cifar10_data()
    classifier_model_path = os.path.join(args.output_dir, f"round_{args.round:02d}", "classifier", "saved_model", "cifar10_classifier.keras")

    if not os.path.exists(classifier_model_path):
        raise FileNotFoundError(f"Classifier model not found: {classifier_model_path}")
    classifier_model = tf.keras.models.load_model(classifier_model_path)

    prev_round_dir = os.path.join(args.output_dir, f"round_{args.round-1:02d}", "segmenter")
    prev_model_path = os.path.join(prev_round_dir, "segmenter_model.keras")

    if os.path.exists(prev_model_path):
        print(f"Loading segmenter from previous round: {prev_model_path}")
        segmenter_model = tf.keras.models.load_model(prev_model_path, compile=False)
        segmenter_model.compile(optimizer='adam', loss=segmenter_loss_binary(classifier_model))
    else:
        segmenter_model = build_mini_unet()

    history = train_segmenter(segmenter_model, classifier_model, train_images, train_labels, test_images, test_labels, round_dir, epochs=args.epochs)
    save_segmenter_results(segmenter_model, history, round_dir)
    print(f"Segmenter round {args.round} completed. Results saved in {round_dir}")
