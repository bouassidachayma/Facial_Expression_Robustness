import sys
import torch
import cv2
import sklearn
import numpy
import pandas

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("OpenCV:", cv2.__version__)
print("Scikit-learn:", sklearn.__version__)
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)

print("\nCUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU test:")

    x = torch.rand(3, 3).cuda()
    print(x)
    print("GPU computation successful!")