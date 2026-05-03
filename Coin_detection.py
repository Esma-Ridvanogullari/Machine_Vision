import cv2
import numpy as np
import os

def process_tray(image_path):
   img=cv2.imread(image_path)

   if img is None:
       print(f"Error: Could not load {image_path}")

       return None

   output_img =img.copy()
   hsv=cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

   lower_orange=np.array([5, 140, 120])
   upper_orange=np.array([25, 255, 255])

   kernel=np.ones((7, 7), np.uint8)
   mask =cv2.inRange(hsv,lower_orange, upper_orange)
   mask=cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

   contours, _=cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
   tray_contour=None
   tray_area=0.0

   if contours:
       tray_contour=max(contours, key=cv2.contourArea)
       tray_area =cv2.contourArea(tray_contour)
       cv2.drawContours(output_img, [tray_contour], -1, (0, 255, 0), 3)

   gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
   blurred_gray=cv2.medianBlur(gray, 7)

   circles=cv2.HoughCircles(
       blurred_gray,
       cv2.HOUGH_GRADIENT,
       dp=1.2,
       minDist=35,
       param1=80,
       param2=45,
       minRadius=20,
       maxRadius=58
   )

   small_in = small_out = big_in = big_out = 0
   if circles is not None and tray_contour is not None:
       circles =np.round(circles[0, :]).astype("int")

       circles=sorted(circles, key=lambda c: c[2])
       max_gap=0
       threshold=0

       for i in range(len(circles) - 1):
           r1 = circles[i][2]
           r2=circles[i+1][2]
           gap=r2 - r1
           if gap > max_gap:
               max_gap = gap
               threshold =(r1 + r2) / 2

       for (x, y, r) in circles:
           dist =cv2.pointPolygonTest(tray_contour, (float(x), float(y)), False)
           is_inside = dist >= 0
           is_big=r>threshold

           if is_big and is_inside:
               big_in+= 1
               color =(0, 255, 0)
           elif is_big and not is_inside:
               big_out += 1
               color =(0, 255, 0)
           elif not is_big and is_inside:
               small_in += 1
               color =(255, 0, 0)
           else:
               small_out += 1
               color =(255, 0, 0)

           cv2.circle(output_img, (x, y), r, color, 2)
           center_color = (255, 255, 255) if is_inside else (255, 0, 255)
           cv2.circle(output_img, (x, y), 3, center_color, -1)

   font = cv2.FONT_HERSHEY_SIMPLEX
   cv2.putText(output_img, f"Area: {tray_area}", (10, 30), font, 0.8, (255, 255, 255), 2)
   cv2.putText(output_img, f"Small & In: {small_in}", (10, 60), font, 0.8, (255, 255, 255), 2)
   cv2.putText(output_img, f"Small & Out: {small_out}", (10, 90), font, 0.8, (255, 255, 255), 2)
   cv2.putText(output_img, f"Big & In: {big_in}", (10, 120), font, 0.8, (255, 255, 255), 2)
   cv2.putText(output_img, f"Big & Out: {big_out}", (10, 150), font, 0.8, (255, 255, 255), 2)

   return output_img

if not os.path.exists('output_images'):
    os.makedirs('output_images')

for i in range(1, 9):
    filename=f"tray{i}.jpg"
    result = process_tray(filename)

    if result is not None:
        cv2.imwrite(f"output_images/result_{filename}", result)
        window_title=f"Detected: {filename} "
        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_title, 600, 800)
        cv2.imshow(window_title, result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()