import cv2
import pickle
from data import people_data

# Load model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

# Load labels
with open("labels.pkl", "rb") as f:
    label_map = pickle.load(f)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        label, confidence = recognizer.predict(face)

        if confidence < 80:
            name = label_map[label]
        else:
            name = "Unknown"

        # Face box
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        # INFO PANEL     
        if name != "Unknown" and name in people_data:
            info = people_data[name]

            cv2.rectangle(frame, (x, y-120), (x+220, y+10), (0,0,0), -1)

            lines = [
                f"Name: {name}",
                f"Age: {info.get('age', '-')}",
                f"Height: {info.get('height', '-')}",
                f"Dept: {info.get('department', '-')}",
                f"Role: {info.get('role', '-')}",
                f"ID: {info.get('id', '-')}",
                f"Status: {info.get('status', '-')}"
            ]

            for i, line in enumerate(lines):
                cv2.putText(frame, line,
                            (x + 5, y - 100 + i*15),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0,255,0), 1)

        else:
            cv2.rectangle(frame, (x, y-40), (x+180, y+10), (0,0,0), -1)

            cv2.putText(frame, "Unknown", (x+5, y-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

            cv2.putText(frame, "No Info Available", (x+5, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

    cv2.imshow("Face Recognition System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()