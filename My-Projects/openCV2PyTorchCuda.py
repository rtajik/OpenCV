from time import time

import cv2
import torch
from PIL import Image
from torchvision import transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose(
    [
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ]
)

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)  # (240, 320) is available
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)  # (240, 320) is available


FPS = 0
count = 0

while 1:
    count += 1
    start_time = time()
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = transform(Image.fromarray(frame)).to(device)

    frame = frame * 255.0
    frame = frame.permute(1, 2, 0).cpu().numpy().astype("uint8")

    cv2.imshow("Camera", frame)

    key = cv2.waitKey(1)  # if keyboard language is persion q ==> ض and 113 ==> 81

    if key == ord("q") or key == 81:
        print("Close")
        break

    during = time() - start_time
    fps = int(1 / during)
    FPS += fps
    # print(f"{during:.4f}")
    # print(fps)

print(frame.shape)
cap.release()
cv2.destroyAllWindows()
print(f"The Mean of FPS for this run is: {FPS // count}fps")
