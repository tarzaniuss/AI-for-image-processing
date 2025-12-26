from utils import face_encodings
import cv2

image = cv2.imread(
    'dataset\Ryan_Gosling\images.jpg'
)

print(face_encodings(image))
print(face_encodings(image)[0].shape)
