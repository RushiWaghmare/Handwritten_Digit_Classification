# Handwritten Digit Classification (MNIST)

## Project Description

This project implements a Convolutional Neural Network (CNN) to classify handwritten digits (0–9) using the MNIST dataset. It demonstrates end-to-end deep learning workflow, including data preprocessing, model training, evaluation, and testing on custom images. The project is structured for easy experimentation and reproducibility, making it suitable for showcasing machine learning and deep learning skills in a resume or portfolio.

## Folder Structure

```
HandWritten_Digit_Classification/
├── Model_Train/             # Training scripts (e.g., Handwritten_Digit_Classification.py)
├── Testing_Images/          # Images for testing the model (e.g., Test1.png, Test2.png)
├── Testing_code/            # Testing scripts (e.g., Test_Code.py)
└── artifacts_digit/         # Saved models, training curves, confusion matrix, classification reports
```

## Setup

1. Clone the repository:

```bash
git clone <repo-url>
cd HandWritten_Digit_Classification
```

2. Install required libraries:

```bash
pip install tensorflow matplotlib scikit-learn numpy
```

## Training

To train the CNN model:

```bash
python Model_Train/Handwritten_Digit_Classification.py --train --epochs 10 --batch 128 --lr 0.001
```

* Training artifacts (models, curves, reports) will be saved in `artifacts_digit/`.

## Testing

To test custom images:

```bash
python Testing_code/Test_Code.py --images Testing_Images/Test1.png Testing_Images/Test2.png
```

* Outputs:

  * Predicted digits printed in the console.
  * Misclassified images saved as `misclassifications.png`.
  * Confusion matrix saved as `confusion_matrix.png`.

## Example Output

```
Predictions:
Test1.png -> 6
Test2.png -> 3
```

### Training Curves

![Accuracy Curve](artifacts_digit/acc_curve.png)
![Loss Curve](artifacts_digit/loss_curve.png)

### Confusion Matrix

![Confusion Matrix](artifacts_digit/confusion_matrix.png)

## Notes

* Input images should be 100×100 pixels in grayscale.
* Both best and final CNN models are saved, allowing comparison.
* Resume-friendly description: highlights deep learning, CNN, MNIST, model evaluation, and custom testing.

## Author

Rushikesh Ratnakar Waghmare
