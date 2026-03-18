import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt


img = cv.imread('crop_field.png', cv.IMREAD_GRAYSCALE)

if img is None:
    raise ValueError("Image not found. Check file path.")

edges = cv.Canny(img, 550, 690)

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title("Original Image")
plt.imshow(img, cmap='gray')

plt.subplot(1,2,2)
plt.title("Canny Edge Image")
plt.imshow(edges, cmap='gray')

plt.show()