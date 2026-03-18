import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt


img = cv.imread('crop_field.png', cv.IMREAD_GRAYSCALE)

if img is None:
    raise ValueError("Image not found. Check file path.")

edges = cv.Canny(img, 550, 690)

indices = np.where(edges != 0)
x = indices[1]
y = indices[0]


plt.figure(figsize=(6,6))
plt.scatter(x, y, s=1)

plt.title("Scatter Plot of Edge Points")
plt.xlabel("x")
plt.ylabel("y")

plt.gca().invert_yaxis()

plt.show()