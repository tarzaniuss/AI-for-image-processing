import pickle
import cv2

from utils import face_encodings, nb_of_matches, face_rects

def recongnize_faces(encodings_pickle_path, example_image_path):
    with open(encodings_pickle_path, "rb") as f:
        name_encodings_dict = pickle.load(f)

    image = cv2.imread(example_image_path)
    encodings = face_encodings(image)
    names = []

    for encoding in encodings:
        counts = {}

        for(name, encoding) in name_encodings_dict.items():
            counts[name] = nb_of_matches(encodings, encoding)

        if(all(count == 0 for count in counts.values())):
            name = "Unknown"
        else:
            name = max(counts, key=counts.get)

        names.append(name)

    for rect, name in zip(face_rects(image), names):
        x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, name, (x1, y1 - 10),
                    cv2.QT_FONT_NORMAL, 0.5, (0, 255, 0), 2)

    cv2.imshow("image", image)
    cv2.waitKey(0)


recongnize_faces("encodings/dicaprio.pickle", "examples/image1.jpg")
recongnize_faces("encodings/dicaprio.pickle", "examples/image2.jpg")
recongnize_faces("encodings/dicaprio.pickle", "examples/image3.jpg")
recongnize_faces("encodings/dicaprio.pickle", "examples/image.jpg")


recongnize_faces("encodings/gosling.pickle", "examples/gosling1.jpg")
recongnize_faces("encodings/gosling.pickle", "examples/gosling2.jpg")
recongnize_faces("encodings/gosling.pickle", "examples/gosling3.jpg")
recongnize_faces("encodings/gosling.pickle", "examples/diesel.jpg")