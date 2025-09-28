import os
import argparse
import random 
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt

# Tensorflow / Keras
import tensorflow as tf
from tensorflow import keras 
from tensorflow.keras import layers

# Sklearn for metrics and baselines
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

#===========================================================================================
# Global config
#===========================================================================================
SEED  = 42
DIGIT_CLASSES = [str(i) for i in range(10)]
ARTIFACT_DIR  = "artifacts_digit"
BEST_MODEL = os.path.join(ARTIFACT_DIR,"digit_cnn.h5")
FINAL_MODEL = os.path.join(ARTIFACT_DIR, "digit_cnn_final.h5")


#===========================================================================================
# Utils
#===========================================================================================

############################################################################################
# Function: set_seed
# Input: seed(int) - random seed value
# Output: None
# Description: Set seed for Python, Numpy, and TensorFlow to ensure reproducibility.
# Author: Rushikesh Ratnakar Waghmare
# Date: 28-09-2025
############################################################################################
def set_seed(seed: int = SEED):
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

############################################################ 
# Function: ensure_dir 
# Inputs: path (str) - directory path 
# Outputs: None 
# Description: Creates directory if it does not exist. 
# Author: Rushikesh Ratnakar Waghmare
# Date: 28-09-2025 
############################################################ 
def ensure_dir(path: str): 
    os.makedirs(path, exist_ok=True) 

############################################################ 
# Function: plot_training_curves 
# Inputs: history (keras.callbacks.History), out_dir (str) 
# Outputs: Saves accuracy and loss curve plots 
# Description: Plots and saves training/validation accuracy and loss curves. 
# Author: Rushikesh Ratnakar Waghmare
# Date: 28-09-2025 
############################################################ 
def plot_training_curves(history, out_dir=ARTIFACT_DIR): 
    ensure_dir(out_dir) 
    # Accuracy 
    plt.figure(figsize=(7, 5)) 
    plt.plot(history.history["accuracy"], label="train_acc") 
    plt.plot(history.history["val_accuracy"], label="val_acc") 
    plt.xlabel("Epoch") 
    plt.ylabel("Accuracy") 
    plt.title("Training vs Validation Accuracy") 
    plt.legend() 
    plt.tight_layout() 
    plt.savefig(os.path.join(out_dir, "acc_curve.png")) 
    plt.close() 
    # Loss 
    plt.figure(figsize=(7, 5)) 
    plt.plot(history.history["loss"], label="train_loss") 
    plt.plot(history.history["val_loss"], label="val_loss") 
    plt.xlabel("Epoch") 
    plt.ylabel("Loss") 
    plt.title("Training vs Validation Loss") 
    plt.legend() 
    plt.tight_layout() 
    plt.savefig(os.path.join(out_dir, "loss_curve.png")) 
    plt.close() 

############################################################ 
# Function: _annotate_confmat 
# Inputs: ax (matplotlib.axes.Axes), cm (np.ndarray), fmt (str) 
# Outputs: Annotated confusion matrix 
# Description: Adds numeric annotations to confusion matrix heatmap. 
# Author: Rushikesh Ratnakar Waghmare
# Date: 28-09-2025 
#############################################################
def _annotate_confmat(ax, cm, fmt="{:.2f}"): 
    n, m = cm.shape 
    thresh = cm.max() / 2.0 
    for i in range(n): 
        for j in range(m): 
            val = cm[i, j] 
            color = "white" if val > thresh else "black" 
            txt = f"{val:.2f}" if isinstance(val, float) else f"{val:d}" 
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8) 

############################################################ 
# Function: plot_confusion_matrix 
# Inputs: y_true (np.ndarray), y_pred (np.ndarray), out_dir (str), normalize (bool) 
# Outputs: Saves confusion matrix plot 
# Description: Generates and saves confusion matrix as image. 
# Author: Rushikesh Ratnakar Waghmare
# Date: 28-09-2025 
############################################################ 
def plot_confusion_matrix(y_true, y_pred, out_dir=ARTIFACT_DIR, normalize=True): 
    ensure_dir(out_dir) 
    cm = confusion_matrix(y_true, y_pred) 
    if normalize: 
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True) 
    fig, ax = plt.subplots(figsize=(8.5, 7)) 
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues") 
    ax.figure.colorbar(im, ax=ax) 
    ax.set( 
        xticks=np.arange(len(DIGIT_CLASSES)), 
        yticks=np.arange(len(DIGIT_CLASSES)), 
        xticklabels=DIGIT_CLASSES, 
        yticklabels=DIGIT_CLASSES, 
        ylabel="True label", 
        xlabel="Predicted label", 
        title="Confusion Matrix (normalized)" if normalize else "Confusion Matrix", 
    ) 
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor") 
    _annotate_confmat(ax, cm) 
    fig.tight_layout() 
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png")) 
    plt.close(fig) 

############################################################ 
# Function: save_classification_report 
# Inputs: y_true (np.ndarray), y_pred (np.ndarray), out_dir (str) 
# Outputs: Saves classification report 
# Description: Prints and saves classification report with precision, recall, and F1 score. 
# Author: Rushikesh Ratnakar Waghmare
# Date: 28-09-2025 
############################################################ 
def save_classification_report(y_true, y_pred, out_dir=ARTIFACT_DIR):
    ensure_dir(out_dir) 
    report = classification_report( 
        y_true, y_pred, target_names=DIGIT_CLASSES, digits=4 
    ) 
    print(report) 
    with open(os.path.join(out_dir, "classification_report.txt"), "w") as f:
        f.write(report)

############################################################ 
# Function: show_misclassifications 
# Inputs: x (np.ndarray), y_true (np.ndarray), y_pred (np.ndarray), limit (int), out_dir (str) 
# Outputs: Saves misclassified images grid 
# Description: Displays and saves examples of misclassified test images. 
# Author: Rushikesh Ratnakar Waghmare
# Date: 28-09-2025 
############################################################ 
def show_misclassifications(x, y_true, y_pred, limit=25, out_dir=ARTIFACT_DIR): 
    ensure_dir(out_dir) 
    wrong = np.where(y_true != y_pred)[0] 
    if len(wrong) == 0: 
        print("No misclassifications") 
        return 

    sel = wrong[:limit] 
    cols = 5 
    rows = int(np.ceil(len(sel) / cols)) 
    plt.figure(figsize=(12, 2.6 * rows)) 
    for i, idx in enumerate(sel, 1):
        img = x[idx].squeeze() 
        plt.subplot(rows, cols, i) 
        plt.imshow(img, cmap="gray") 
        plt.title(f"T:{DIGIT_CLASSES[y_true[idx]]}\nP:{DIGIT_CLASSES[y_pred[idx]]}", fontsize=9) 
        plt.axis("off") 
    plt.tight_layout() 
    plt.savefig(os.path.join(out_dir, "misclassifications.png")) 
    plt.close() 

############################################################ 
# Function: save_label_map 
# Inputs: out_dir (str) 
# Outputs: Saves label mapping file 
# Description: Saves numeric-to-class name mapping (0–9) for MNIST digits. 
# Author: Rushikesh Ratnakar Waghmare
# Date: 28-09-2025 
############################################################ 
def save_label_map(out_dir=ARTIFACT_DIR): 
    ensure_dir(out_dir) 
    with open(os.path.join(out_dir, "label_map.txt"), "w") as f: 
        for i, name in enumerate(DIGIT_CLASSES): 
            f.write(f"{i}: {name}\n") 

############################################################
# Function: save_summary 
# Inputs: test_acc (float), test_loss (float), epochs (int), out_dir (str) 
# Outputs: Saves summary text file 
# Description: Saves final model performance summary and artifact list. 
# Author: Rushikesh Ratnakar Waghmare
# Date: 28-09-2025 
############################################################ 
def save_summary(test_acc, test_loss, epochs, out_dir=ARTIFACT_DIR): 
    ensure_dir(out_dir) 
    with open(os.path.join(out_dir, "summary.txt"), "w") as f: 
        f.write( 
            "MNIST Digits CNN Summary\n" 
            "========================\n" 
            f"Test Accuracy: {test_acc:.4f}\n" 
            f"Test Loss    : {test_loss:.4f}\n" 
            f"Epochs       : {epochs}\n" 
            "Artifacts    : acc_curve.png, loss_curve.png, confusion_matrix.png,\n" 
            "               misclassifications.png, classification_report.txt,\n" 
            "               label_map.txt, digits_cnn.h5, digits_cnn_final.h5\n" 
        ) 
