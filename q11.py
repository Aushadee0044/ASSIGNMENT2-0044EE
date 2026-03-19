import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import RANSACRegressor
from sklearn.linear_model import LinearRegression

img = cv.imread("crop_field.png", 0)

if img is None:
    print("Error: Image not found!")
    exit()

edges = cv.Canny(img, 550, 690)

indices = np.where(edges > 0)
x = indices[1]
y = indices[0]

X = x.reshape(-1, 1)

ransac = RANSACRegressor(
    LinearRegression(),
    min_samples=0.5,
    residual_threshold=5
)

ransac.fit(X, y)

slope = ransac.estimator_.coef_[0]
intercept = ransac.estimator_.intercept_

theta = np.degrees(np.arctan(slope))

print("Estimated crop field angle (RANSAC):", round(theta, 2), "degrees")

x_line = np.linspace(min(x), max(x), 1000)
y_line = slope * x_line + intercept


plt.figure(figsize=(8, 6))
plt.scatter(x, y, s=1, label="Edge Points")
plt.plot(x_line, y_line, color='green', linewidth=2, label="RANSAC Line")

plt.gca().invert_yaxis()
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Crop Field Direction Estimation using RANSAC")
plt.legend()
plt.show()