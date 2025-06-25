import av
import cv2
import numpy as np

rtsp_url = "rtsp://10.0.1.3:8080/h264_ulaw.sdp"

container = av.open(rtsp_url)

for frame in container.decode(video=0):
    img = frame.to_ndarray(format='bgr24')
    cv2.imshow("RTSP Stream (PyAV)", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cv2.destroyAllWindows()
