import cv2

# Loading cascades
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

profile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_profileface.xml'
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resizing for better performance
    frame = cv2.resize(frame, (640, 480))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detecting faces
    front_faces = face_cascade.detectMultiScale(gray, 1.2, 5)
    side_faces = profile_cascade.detectMultiScale(gray, 1.2, 5)

    # Detecting flipped side faces
    flipped = cv2.flip(gray, 1)
    flipped_faces = profile_cascade.detectMultiScale(flipped, 1.2, 5)

    # Converting flipped coordinates
    for (x, y, w, h) in flipped_faces:
        x_original = frame.shape[1] - x - w
        side_faces = list(side_faces) + [(x_original, y, w, h)]

    # Combining all detections
    all_faces = list(front_faces) + list(side_faces)

    
    unique_faces = []
    for (x, y, w, h) in all_faces:
        duplicate = False
        for (ux, uy, uw, uh) in unique_faces:
            if abs(x - ux) < 20 and abs(y - uy) < 20:
                duplicate = True
                break
        if not duplicate:
            unique_faces.append((x, y, w, h))

    #square box
    for (x, y, w, h) in unique_faces:
        size = max(w, h)

        cx = x + w // 2
        cy = y + h // 2

        x_new = cx - size // 2
        y_new = cy - size // 2

        # Keep inside frame bounds
        x_new = max(0, x_new)
        y_new = max(0, y_new)

        cv2.rectangle(frame,
                      (x_new, y_new),
                      (x_new + size, y_new + size),
                      (0, 255, 0), 2)

    cv2.imshow("Face Detection (Final)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()