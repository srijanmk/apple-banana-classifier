# Apple vs. Banana Classifier

A small convolutional neural network (CNN) in PyTorch that tells apples from bananas. 
I built it to learn how image classification works from start to finish: preparing the data, building a CNN, training it, testing it, and using the saved model on new photos.

Works best on an apple or banana on a plain, light background. photos need to be converted to JPG before testing.

## How to Run

The trained model (`apple_banana.pth`) is in this repo.

```bash
pip install torch torchvision pillow
python predict.py your_photo.jpg
