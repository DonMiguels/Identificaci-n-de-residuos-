import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("model/modelo_residuos.h5")

classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

IMG_SIZE = 224

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("No se pudo abrir la cámara.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    prediction = model.predict(img, verbose=0)
    class_index = np.argmax(prediction)
    label = classes[class_index]
    confidence = round(np.max(prediction) * 100, 2)

    texto = f"{label} ({confidence}%)"

    cv2.putText(frame, texto, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.imshow("Deteccion de Residuos", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()