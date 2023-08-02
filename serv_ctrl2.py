# Ultralytics YOLO 🚀, AGPL-3.0 license

import torch
import cv2
from ultralytics.yolo.engine.predictor import BasePredictor
from ultralytics.yolo.engine.results import Results
from ultralytics.yolo.utils import DEFAULT_CFG, ROOT, ops
from pyfirmata import Arduino,SERVO,util
from time import sleep
import multiprocessing
import pyautogui
vid = cv2.VideoCapture(0)
frame_counter=0
global rows,cols
rows=0
cols=0
port = '/dev/ttyACM0'
pin= 10
board=Arduino(port)
board.digital[pin].mode=SERVO
flag=0
pos=90
def rotateservo(pin,angle):
    board.digital[pin].write(angle)
    sleep(0.015)
class DetectionPredictor(BasePredictor):
    def postprocess(self, preds, img, orig_imgs):
        """Postprocesses predictions and returns a list of Results objects."""
        flag=0
        global rows,cols

        preds = ops.non_max_suppression(preds,
                                        self.args.conf,
                                        self.args.iou,
                                        agnostic=self.args.agnostic_nms,
                                        max_det=self.args.max_det,
                                        classes=self.args.classes)

        results = []
        for i, pred in enumerate(preds):
            orig_img = orig_imgs[i] if isinstance(orig_imgs, list) else orig_imgs
            if not isinstance(orig_imgs, torch.Tensor):
                pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
            path = self.batch[0]
            img_path = path[i] if isinstance(path, list) else path
            results.append(Results(orig_img=orig_img, path=img_path, names=self.model.names, boxes=pred))
            det_img = results[-1].plot()
            for res in results:
                boxes = res.boxes  # get the predicted boxes
                for box in boxes:
                    # print(box.xywh)
                    if str(str(self.model.names[int(box.cls)])== 'cell_phone'):
                        x = int(box.xywh[0][0])
                        y = int(box.xywh[0][1])
                        w = int(box.xywh[0][2])
                        h = int(box.xywh[0][3])
                        i = int(box.cls)
                        c = str(self.model.names[i])
                        while (flag == 0):

                            if (((cols / 2) - 5) < x < ((cols / 2) + 5)):
                                flag = 1
                            elif (x < ((cols / 2) + 2)):
                                pos = pos + 2
                                rotateservo(10, pos)
                            elif (x < ((cols / 2) + 2)):
                                pos = pos - 2
                                rotateservo(10, pos)


            cv2.waitKey(100)

        return results


def predict(cfg=DEFAULT_CFG, use_python=False):
    """Runs YOLO model inference on input image(s)."""
    frame_counter = 0
    while True:
        global img
        ret, img = vid.read()
        frame_counter += 1  # Increment the frame counter

        # Process the frame only when the counter is divisible by 3
        if frame_counter % 4 == 0:
            model = cfg.model or 'yolov8n.pt'
            source = img
            args = dict(model=model, source=source)
            if use_python:
                from ultralytics import YOLO
                YOLO(model)(**args)
            else:
                predictor = DetectionPredictor(overrides=args)
                predictor.predict_cli()



def cam():
    vid = cv2.VideoCapture(0)
    while True:

        ret, frame = vid.read()

        # Display the resulting frame
        #cv2.imshow('frame', img)
        cv2.imshow('Processed Image',frame)
        # the 'q' button is set as the
        # quitting button you may use any
        # desired button of your choice
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
x1 = multiprocessing.Process(target=predict, args=())
x2 = multiprocessing.Process(target=cam, args=())
if __name__ == '__main__':
    x1.start()
    x2.start()





