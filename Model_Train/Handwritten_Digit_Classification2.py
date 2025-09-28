import os
import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, classification_report

# ===============================
# Config
# ===============================
SEED = 42
DIGIT_CLASSES = [str(i) for i in range(10)]
ARTIFACT_DIR = "artifacts_digit"
BEST_MODEL = os.path.join(ARTIFACT_DIR, "digit_cnn.h5")
FINAL_MODEL = os.path.join(ARTIFACT_DIR, "digit_cnn_final.h5")
EPOCHS = 10
BATCH_SIZE = 128
LR = 0.001

# ===============================
# Utils
# ===============================
def set_seed(seed=SEED):
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def plot_training_curves(history):
    ensure_dir(ARTIFACT_DIR)
    plt.figure(figsize=(7,5))
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.title('Accuracy')
    plt.savefig(os.path.join(ARTIFACT_DIR,'acc_curve.png')); plt.close()

    plt.figure(figsize=(7,5))
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.title('Loss')
    plt.savefig(os.path.join(ARTIFACT_DIR,'loss_curve.png')); plt.close()

def _annotate_confmat(ax, cm):
    n,m = cm.shape
    thresh = cm.max()/2
    for i in range(n):
        for j in range(m):
            val = cm[i,j]
            color = 'white' if val > thresh else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', color=color, fontsize=8)

def plot_confusion_matrix(y_true, y_pred):
    ensure_dir(ARTIFACT_DIR)
    cm = confusion_matrix(y_true, y_pred)
    cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8,7))
    im = ax.imshow(cm, cmap='Blues')
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(DIGIT_CLASSES)),
        yticks=np.arange(len(DIGIT_CLASSES)),
        xticklabels=DIGIT_CLASSES,
        yticklabels=DIGIT_CLASSES,
        xlabel='Predicted',
        ylabel='True',
        title='Confusion Matrix (Normalized)'
    )
    _annotate_confmat(ax, cm)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    fig.tight_layout()
    fig.savefig(os.path.join(ARTIFACT_DIR,'confusion_matrix.png'))
    plt.close(fig)

def save_classification_report(y_true, y_pred):
    ensure_dir(ARTIFACT_DIR)
    report = classification_report(y_true, y_pred, target_names=DIGIT_CLASSES, digits=4)
    print(report)
    with open(os.path.join(ARTIFACT_DIR,'classification_report.txt'),'w') as f:
        f.write(report)

def show_misclassifications(x, y_true, y_pred, limit=25):
    ensure_dir(ARTIFACT_DIR)
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong)==0: return
    sel = wrong[:limit]; cols=5; rows=int(np.ceil(len(sel)/cols))
    plt.figure(figsize=(12,2.6*rows))
    for i, idx in enumerate(sel,1):
        plt.subplot(rows,cols,i)
        plt.imshow(x[idx].squeeze(), cmap='gray')
        plt.title(f"T:{DIGIT_CLASSES[y_true[idx]]}\nP:{DIGIT_CLASSES[y_pred[idx]]}", fontsize=9)
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR,'misclassifications.png'))
    plt.close()

def save_label_map():
    ensure_dir(ARTIFACT_DIR)
    with open(os.path.join(ARTIFACT_DIR,'label_map.txt'),'w') as f:
        for i,name in enumerate(DIGIT_CLASSES):
            f.write(f"{i}: {name}\n")

def save_summary(test_acc, test_loss):
    ensure_dir(ARTIFACT_DIR)
    with open(os.path.join(ARTIFACT_DIR,'summary.txt'),'w') as f:
        f.write(
            f"MNIST Digits CNN Summary\n"
            f"========================\n"
            f"Test Accuracy: {test_acc:.4f}\n"
            f"Test Loss    : {test_loss:.4f}\n"
            f"Epochs       : {EPOCHS}\n"
            "Artifacts    : acc_curve.png, loss_curve.png, confusion_matrix.png,\n"
            "               misclassifications.png, classification_report.txt,\n"
            "               label_map.txt, digit_cnn.h5, digit_cnn_final.h5\n"
        )

# ===============================
# Main
# ===============================
def main():
    set_seed()

    # Load MNIST
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = x_train.astype('float32')/255
    x_test = x_test.astype('float32')/255
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    y_train_cat = keras.utils.to_categorical(y_train, 10)
    y_test_cat = keras.utils.to_categorical(y_test, 10)

    # Build CNN
    model = keras.Sequential([
        layers.Conv2D(32,(3,3),activation='relu',input_shape=(28,28,1)),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64,(3,3),activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer=keras.optimizers.Adam(LR),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    # Train
    history = model.fit(x_train, y_train_cat, validation_split=0.1,
                        epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)
    
    # Save models
    ensure_dir(ARTIFACT_DIR)
    model.save(BEST_MODEL)
    model.save(FINAL_MODEL)

    # Evaluate
    test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"Test Accuracy: {test_acc:.4f}, Test Loss: {test_loss:.4f}")

    # Post-training analysis
    plot_training_curves(history)
    y_pred = model.predict(x_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    plot_confusion_matrix(y_test, y_pred_classes)
    save_classification_report(y_test, y_pred_classes)
    show_misclassifications(x_test, y_test, y_pred_classes)
    save_label_map()
    save_summary(test_acc, test_loss)

if __name__=="__main__":
    main()
