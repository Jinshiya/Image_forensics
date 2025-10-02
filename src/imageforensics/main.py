import cv2
import numpy as np
from ultralytics import YOLO # Import YOLO for the model inference part
import numpy as np
from skimage.transform import rotate
from deskew import determine_skew
import torch

# ---- CONFIG ----
IMAGE_PATH = r"C:\Users\Safeer\Desktop\Jinshiya\Project1\ImageForensics\images\image (3).jpg"
MODEL_PATH = "seg_v3.pt"
CONFIDENCE = 0.85
RESIZE_W, RESIZE_H = 640, 480
PADDING = 10

# ---- LOAD IMAGE ----
image = cv2.imread(IMAGE_PATH)
W0, H0 = image.shape[1], image.shape[0]
if image is None:
    print(f"Could not load image from {IMAGE_PATH}")

# image = cv2.resize(image, (RESIZE_W, RESIZE_H))

# ---- LOAD MODEL AND GET THE RESULTING BOUNDING BOX ----

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = YOLO(MODEL_PATH)  
model.to(device)

results = model(image, conf = 0.85, verbose=False)[0]

xmin, ymin, xmax, ymax = results.boxes.xyxy.cpu().numpy().squeeze().astype(np.int32)

# ---- ADJUST BOUNDING BOX WITH PADDING ----
xmin = max(0, xmin - PADDING)
ymin = max(0, ymin - PADDING)
xmax = min(image.shape[1], xmax + PADDING)
ymax = min(image.shape[0], ymax + PADDING)

# ---- PERSPECTIVE TRANSFORM ----
src_pts = np.array([[xmin, ymin], [xmin, ymax], [xmax, ymin], [xmax, ymax]], dtype="float32")
dst_pts = np.array([[0, 0], [0,RESIZE_H], [RESIZE_W, 0], [RESIZE_W, RESIZE_H]], dtype="float32")
M = cv2.getPerspectiveTransform(src_pts, dst_pts)
transformed = cv2.warpPerspective(image, M, (RESIZE_W, RESIZE_H)) 

# ---- SKEW CORRECTION ----

grayscale = cv2.cvtColor(transformed, cv2.COLOR_BGR2GRAY) 
angle = determine_skew(grayscale)
rotated = rotate(transformed, angle) * 255
rotated = rotated.astype(np.uint8)

# ---- OUTPUT ----
print(f"Detected skew angle: {angle:.2f} degrees")
print(f"Output image is: {rotated}")

 
# ---- SEGMENTATION MASK ----

# Overlay mask on image for visualization
#Convert mask to 3-channel BGR
# mask_bgr = cv2.cvtColor(mask.astype(np.uint8), cv2.COLOR_GRAY2BGR)
# overlay = cv2.addWeighted(image, 0.7, mask_bgr, 0.3, 0)

# ---- DISPLAY RESULTS ----
# cv2.imshow("Corrected frame", rotated)
# cv2.imshow("Transformed", transformed)
# # cv2.imshow("Mask Overlay", overlay) 
# cv2.imshow("Original Image", image)
# # cv2.imshow("Segmentation Mask", mask.astype(np.uint8))
# cv2.waitKey(0)
# cv2.destroyAllWindows()

