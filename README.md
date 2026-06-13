# Object Detection using TensorFlow

This project demonstrates a simple object detection workflow using TensorFlow, built around the MNIST digit dataset. The notebook constructs a custom multi-task model that predicts both digit classification and bounding box coordinates for digits randomly placed inside a larger image.

## Project Summary

- **Notebook:** `Object Detection using TensorFlow.ipynb`
- **Primary library:** TensorFlow
- **Dataset:** MNIST from `tf.keras.datasets.mnist`
- **Task:** Digit classification + bounding box regression
- **Image size:** 75 x 75 pixels
- **Model outputs:**
  - `classification` (10 classes)
  - `bounding_box` (4 normalized coordinates)

## What the notebook actually does

1. Imports TensorFlow, NumPy, Matplotlib, PIL, and TensorFlow Datasets (`tfds` is imported but not used for loading data).
2. Defines utilities for drawing bounding boxes and visualizing digit images.
3. Builds a preprocessing pipeline that:
   - loads MNIST images from `tf.keras.datasets.mnist`
   - pads each 28x28 digit into a 75x75 image at a random location
   - normalizes pixel values to `[0, 1]`
   - converts digit labels into one-hot vectors
   - computes normalized bounding box coordinates for the digit location
4. Creates separate training and validation `tf.data.Dataset` pipelines.
5. Defines a custom Keras model with:
   - 3 convolutional layers + average pooling
   - dense layers
   - separate output heads for classification and bounding box regression
6. Compiles the model using:
   - optimizer: `adam`
   - loss: `categorical_crossentropy` for classification and `mse` for bounding box regression
   - metrics: classification accuracy and bounding box MSE
7. Trains the model for 20 epochs and evaluates it on the validation dataset.
8. Visualizes sample images with predicted and ground-truth bounding boxes.
9. Computes intersection-over-union (IoU) between predicted boxes and truth boxes.

<img width="1570" height="350" alt="download (5)" src="https://github.com/user-attachments/assets/92390f98-9e2d-409f-81eb-d9b2c6b10076" />



## Key implementation details

- The notebook uses `tf.distribute.get_strategy()` to detect available devices and multiply the batch size accordingly.
- Training dataset uses shuffle, repeat, batch, and prefetch.
- Validation dataset is batched with `10000` and repeated, then evaluated with a single validation step.
- Bounding box coordinates are stored as normalized values: `[xmin, ymin, xmax, ymax]`.
- The visualization code shows both predicted and true boxes for randomly selected sample images.

## Requirements

- Python 3.12.10
- TensorFlow
- NumPy
- Matplotlib
- Pillow

## How to run

1. Open `Object Detection using TensorFlow.ipynb` in Jupyter or VS Code Notebook.
2. Run cells sequentially from top to bottom.
3. Verify that the dataset loads successfully and the model summary appears.
4. Train the model and inspect the plots for classification and bounding box metrics.

## Notes

- The notebook imports `tensorflow_datasets as tfds`, but the MNIST data is actually loaded through `tf.keras.datasets.mnist`.
- The bounding box labels are generated dynamically by padding each MNIST digit into a larger blank image.
- This is a simplified demonstration of object detection using a single object per image.

## Screenshot / Attachments

<img width="565" height="435" alt="download (2)" src="https://github.com/user-attachments/assets/eac1f4e6-f657-4fc8-b26a-e1251dc52d38" />

<img width="556" height="435" alt="download (3)" src="https://github.com/user-attachments/assets/3d347d0c-b1c7-4425-a9f6-662dce48ba56" />

<img width="547" height="435" alt="download (4)" src="https://github.com/user-attachments/assets/4e47c0c3-b0a9-4d1d-ad10-9ebdfbeb9dc9" />

<img width="1117" height="698" alt="Screenshot 2026-06-13 103147" src="https://github.com/user-attachments/assets/766b6620-17e6-4230-a027-f877c25e738c" />




## File list

- `Object Detection using TensorFlow.ipynb` - main notebook containing the full implementation
- `Object Detection using TensorFlow.html` - rendered notebook export
- `README.md` - project overview and usage notes
