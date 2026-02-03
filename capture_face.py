import cv2
import os

# Ask for the person's name
person_name = input("Enter the name of the person: ").strip()
save_dir = os.path.join("known_faces", person_name)

# Create directory if it doesn't exist
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# Initialize webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print(f"Capturing face images for {person_name}. Press 'q' to stop...")

img_count = 0
max_images = 20  # Capture this many images

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture frame.")
        break

    # Display the frame
    cv2.imshow("Capture Face", frame)

    # Save image every 5 frames or so
    img_name = os.path.join(save_dir, f"{person_name}_{img_count}.jpg")
    cv2.imwrite(img_name, frame)
    print(f"Saved: {img_name}")
    img_count += 1

    # Press 'q' to stop or stop after max_images
    if cv2.waitKey(100) & 0xFF == ord('q') or img_count >= max_images:
        break

# Release and cleanup
cap.release()
cv2.destroyAllWindows()
print(f"Finished capturing {img_count} images for {person_name}.")
