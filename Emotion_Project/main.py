import cv2
from deepface import DeepFace
import os

def find_image():
    valid_extensions = ('.jpg', '.jpeg', '.png')
    files = [f for f in os.listdir('.') if f.lower().endswith(valid_extensions)]
    return files[1] if files else None

img_path = find_image()

if img_path:
    try:
        print(f"Analyzing {img_path}... Please wait.")
        
        # 1. Analyze Emotion
        results = DeepFace.analyze(img_path=img_path, actions=['emotion'], enforce_detection=False)

        # 2. Image Load karein
        img = cv2.imread(img_path)

        # 3. FIX: Agar image bahut badi hai toh use 800px width par le aao
        height, width = img.shape[:2]
        if width > 1000:
            scaling_factor = 800 / width
            img = cv2.resize(img, None, fx=scaling_factor, fy=scaling_factor)
            # Naye coordinates ke liye results ko bhi scale karna padega
        else:
            scaling_factor = 1

        for face in results:
            # Scale coordinates back to resized image
            x = int(face['region']['x'] * scaling_factor)
            y = int(face['region']['y'] * scaling_factor)
            w = int(face['region']['w'] * scaling_factor)
            h = int(face['region']['h'] * scaling_factor)
            
            emotion = face['dominant_emotion']

            # Green Box aur Text
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.putText(img, emotion.upper(), (x, y - 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        # 4. Final Window
        cv2.imshow('Emotion Detector', img)
        print("Success! Press any key to exit.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    except Exception as e:
        print(f"Error: {e}")
else:
    print("No image found in folder.")