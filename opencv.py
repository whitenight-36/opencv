import cv2
import numpy as np
img = cv2.imread(r"C:\Users\USER\Desktop\opencv\sample.jpg")
cv2.imshow("Image", img)
cv2.imwrite("new.jpg", img)
resized = cv2.resize(img, (300,300))
cv2.imshow("Resized Image", resized)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   
cv2.imshow("ALBY MON", gray) 
blur = cv2.GaussianBlur(img, (5,5), 0)
cv2.imshow("Blurred Image", blur)
edges=cv2.Canny(img,200,300)
cv2.imshow("Edges",edges)
cv2.line(img, (0,0), (500,500), (255,0,0), 2)
cv2.imshow("Image with Line", img)
cv2.rectangle(img, (50,50), (200,200), (0,255,0), 3)
cv2.imshow("Image with Rectangle", img)
cv2.circle(img, (100,100), 50, (0,0,255), 2)
cv2.imshow("Image with Circle", img)
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
cv2.imshow("Rotated Image", rotated)
flip = cv2.flip(img, 1)
cv2.imshow("Flipped Image", flip)
crop = img[100:400, 100:400]
cv2.imshow("Cropped Image", crop)
rev,thresh = cv2.threshold(gray,127,255,cv2.THRESH_BINARY)
cv2.imshow("Threshold Image", thresh)
face = cv2.CascadeClassifier(cv2.data.haarcascades +'haarcascade_frontalface_default.xml')
faces = face.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
for (x,y,w,h) in faces:
    cv2.rectangle(img, (x,y), (x+w, y+h), (255,0,0), 2)
cv2.imshow("Detected Faces", img)
kernel = np.ones((5,5), np.uint8)
erode = cv2.erode(img, kernel)
cv2.waitKey(0)
cv2.destroyAllWindows()
