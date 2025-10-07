import cv2
import numpy as np
from ultralytics import YOLO # Import YOLO for the model inference part
import numpy as np
from skimage.transform import rotate
from deskew import determine_skew
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import base64



# Initialize FastAPI app
app = FastAPI(
    title="Image Deskew and Perspective Correction API",
    description="Uses YOLO for object detection and apply perspective transform and deskewing.",
    version="1.0.0"
)

# Pydantic model for the API response
class ImageProcessingResponse(BaseModel):
    """Defines the structure of the JSON response."""
    skew_angle: float
    processed_image_base64: str
    message: str = "Image processed successfully."

# ---- CONFIG ----
IMAGE_PATH = r"C:\Users\Safeer\Desktop\Jinshiya\Project1\ImageForensics\images\image (3).jpg"
MODEL_PATH = "seg_v3.pt"
CONFIDENCE = 0.85
RESIZE_W, RESIZE_H = 640, 480
PADDING = 10

# Global variables for model and device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = None

# --- MODEL LOADING (Startup Event) ---
@app.on_event("startup")
async def load_model():
    """Load the YOLO model when the FastAPI application starts."""
    global model, device
    try:
        print(f"Using device: {device}")
        model = YOLO(MODEL_PATH)
        model.to(device)
        print(f"Successfully loaded model from {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading model: {e}")
        # In a real-world scenario, you might raise an er

# Utility function to process the image
def process_image(image_data: np.ndarray) -> np.ndarray:
    """The core logic to process the image."""
    if model is None:
        raise RuntimeError("Model is not loaded. Cannot process image.")

    image = image_data
    W0, H0 = image.shape[1], image.shape[0]

    # model Inference
    results = model(image, conf=CONFIDENCE, verbose=False)[0]

    if not results.boxes:
        raise ValueError("No objects detected by the model.")

    # Get the primary bounding box (assuming only one is relevant or taking the first)
    xmin, ymin, xmax, ymax = results.boxes.xyxy.cpu().numpy().squeeze()[:4].astype(np.int32)
    
    # Adjust Bounding Box with Padding
    xmin = max(0, xmin - PADDING)
    ymin = max(0, ymin - PADDING)
    xmax = min(W0, xmax + PADDING)
    ymax = min(H0, ymax + PADDING)

    # Perspective Transform

    src_pts = np.array([[xmin, ymin], [xmin, ymax], [xmax, ymin], [xmax, ymax]], dtype="float32")
    dst_pts = np.array([[0, 0], [0, RESIZE_H], [RESIZE_W, 0], [RESIZE_W, RESIZE_H]], dtype="float32")
    
    # Check if we have four distinct points, otherwise cv2.getPerspectiveTransform will fail
    if src_pts.shape[0] != 4 or dst_pts.shape[0] != 4:
        raise ValueError("Invalid number of points for perspective transform.")

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    transformed = cv2.warpPerspective(image, M, (RESIZE_W, RESIZE_H))

    # Skew Correction
    grayscale = cv2.cvtColor(transformed, cv2.COLOR_BGR2GRAY)
    angle = determine_skew(grayscale)
    
    # Rotate the image
    rotated = rotate(transformed, angle, resize=True) * 255
    rotated = rotated.astype(np.uint8)
    
    print(f"Detected skew angle: {angle:.2f} degrees")
    return rotated, angle

# --- API ENDPOINT ---
@app.post("/process_image/", response_model=ImageProcessingResponse)
async def handle_image_upload(file: UploadFile = File(...)):
    """Endpoint to upload an image and get the processed image."""
    # Validate file type
    if file.content_type not in ["image/jpeg", "image/png", "image/tiff"]:
        raise HTTPException(
            status_code=400, 
            detail="Invalid file type. Only JPEG, PNG, or TIFF are supported."
        )

    # Read the uploaded file into a memory buffer
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    
    # Decode the image using OpenCV
    img_data = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_data is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    try:
        processed_image, skew_angle = process_image(img_data)
        
        # Encode the processed image back to a binary format (JPEG), lets use a memory buffer for the encoding
        is_success, buffer = cv2.imencode(".jpg", processed_image)
        if not is_success:
            raise HTTPException(status_code=500, detail="Could not encode processed image to JPEG.")
        
        # Convert the binary data to a Base64 string
        image_base64 = base64.b64encode(buffer.tobytes()).decode("utf-8")
        
        # Return the JSON response
        return ImageProcessingResponse(
            skew_angle=round(skew_angle, 2),
            processed_image_base64=image_base64
        )
        
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re:
        raise HTTPException(status_code=503, detail=str(re) + " Please check server logs.")
    except Exception as e:
        # Catch all other exceptions for robust handling
        print(f"An unexpected error occurred: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during image processing.")



# ---- DISPLAY RESULTS ----
# cv2.imshow("Corrected frame", rotated)
# cv2.imshow("Transformed", transformed)
# # cv2.imshow("Mask Overlay", overlay) 
# cv2.imshow("Original Image", image)
# # cv2.imshow("Segmentation Mask", mask.astype(np.uint8))
# cv2.waitKey(0)
# cv2.destroyAllWindows()

