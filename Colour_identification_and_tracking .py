import cv2 as cv
import numpy as np
import sys

LAST_CENTER=None

def secret_image_processing(frame, is_video=True):
    global LAST_CENTER
    hsv = cv.cvtColor(frame,cv.COLOR_BGR2HSV)

    lower_red0 =np.array([0, 220, 130], np.uint8)
    upper_red0 =np.array([10, 255, 255], np.uint8)
    mask0 =cv.inRange(hsv, lower_red0, upper_red0)

    lower_red1=np.array([175, 150, 0], np.uint8)
    upper_red1 = np.array([179, 255, 255], np.uint8)
    mask1=cv.inRange(hsv, lower_red1, upper_red1)

    combined_mask=mask0 | mask1

    kernel = np.ones((5, 5), np.uint8)
    mask_cleaned =cv.morphologyEx(combined_mask, cv.MORPH_OPEN, kernel)
    mask_cleaned = cv.morphologyEx(mask_cleaned, cv.MORPH_CLOSE, kernel)

    contours, _= cv.findContours(mask_cleaned, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    center=None
    if contours:
        largest_contour =max(contours, key=cv.contourArea)

        if cv.contourArea(largest_contour)>200:

            cv.drawContours(frame, [largest_contour], -1, (255, 255, 255), 2)

            M=cv.moments(largest_contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                center = (cX, cY)
                LAST_CENTER = center

                cv.circle(frame, (cX, cY), 3, (255, 255, 255), -1)
                cv.putText(frame, "Red ball", (cX - 30, cY - 15),
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    if center is None and LAST_CENTER is not None:
        cv.circle(frame,LAST_CENTER, 10, (0, 0, 255), 2)
        cv.putText(frame, "LOST", (LAST_CENTER[0] - 20, LAST_CENTER[1] - 15),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    return frame

window_name="Red Ball Tracking "
cv.namedWindow(window_name)

if __name__ == "__main__":
    print("Starting Program 1")
    img =cv.imread("red_ball.jpg")

    if img is None:
        print("Error: red_ball.jpg not found.")
    else:
        processed_img= secret_image_processing(img, is_video=False)

        cv.imshow(window_name, processed_img)
        print("Press any key on the image window to close it and start the video")
        cv.waitKey(0)
        cv.destroyAllWindows()

    print("\nStarting Program 2")
    video_path ="rgb_ball_720.mp4"
    cap = cv.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        sys.exit(1)
    LAST_CENTER=None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Video finished.")
            break

        processed_frame =secret_image_processing(frame)
        cv.imshow(window_name, processed_frame)

        if cv.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv.destroyAllWindows()
