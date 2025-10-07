# Image Deskew using OpenCV, python, Poetry, Segmentation Model, FASTAPI and deskew library.

### 1. Install Dependencies
Install required libraries with **Poetry**:

```bash
poetry add ultralytics deskew scikit-image 
```

### 2. Run the code

```bash

cd src/imageforensics
poetry run python ./main.py
```

### Solution Approach: 

The backgrounds where the documents are kept were varying making the traditional OpenCV approaches. I decided to train a model to detect the documents in the image, then find the skewed angle of the document and, deskew and crop them using OpenCV techniques.

#### Steps

1.  **Document Detection using segmentation model.**
    - Trained segmentation model to detect documents in image.
    - ***Why Segmentation?***
      - Segmentation model gives clean masks of the document in the image. 
      - Traditional OpenCV edge detection methods are not robust aacross varied images. 
      - Chose YOLOv8 segmentation model as it is the most robust architecture from my experience. 
      - Didn't use the mask to get the corner points as it was failing for most of the sample images. Used the bounding boxes returned by the model since it is already closer to object. Initial plan was to use CV method approxPolyDP, but it failed for most of the cases.
    - Did a ** Perspective transform ** to get the image with only document with sufficient padding. Padding is choosen a value of 10.
    - ***Tasks done for this:-***
      - Collected data from the internet.
      - Labelled using roboflow tool.
      - Data preparation and preprocessing: Augmented images added, preprocessed image added in the training data for robustness.
      - Trained model in google colab.
      - Run the inference (in GPU to save execution time).
  

2.  **Determine Skew**
     - Used a python library deskew which uses Canny edge detection and Hough line transform to calculate skew angle.

3.  **Deskewing and rotation**
    - Used rotate from scikit-image to align document based on the angle obtained
    from deskew library. 
    - Popular choice in literature.

#### I tried to install cuda using poetry, it took way more time than I expected. I couldn't complete its installation to use for now. I have already configured it in pyproject.toml, you have to install the below in bash to run inferences in GPU.

```bash

poetry add torch torchvision --source pytorch_cuda 
```


## Bonus

Converted the program to a small FAST API application. Can be run as below:

```bash

cd src\imageforensics
poetry run uvicorn app:app --reload

 ```



