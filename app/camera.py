import cv2

# Open the default camera (usually the first one)
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not access the camera.")
else:
    print("Press 'q' to quit the camera feed.")
    while True:
        # Capture frame-by-frame
        ret, frame = camera.read()
        
        if not ret:
            print("Error: Failed to capture frame.")
            break
        
        # Display the resulting frame
        cv2.imshow('Camera Feed', frame)
        
        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Release the camera and close all OpenCV windows
camera.release()
cv2.destroyAllWindows()

Key Points:
cv2.VideoCapture(0): Opens the default camera. Use 1, 2, etc., for additional cameras.
cv2.imshow(): Displays the camera feed in a window.
cv2.waitKey(1): Waits for a key press. The 1 specifies a delay of 1 millisecond.