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


m, c = np.polyfit(x, y, 1)


y_fit = m * x + c

plt.figure(figsize=(6,6))

plt.scatter(x, y, s=1, label="Edge Points")

plt.plot(x, y_fit, 'r', label="Least Squares Fit")

plt.title("Least Squares Line Fitting")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()

plt.gca().invert_yaxis()

plt.show()