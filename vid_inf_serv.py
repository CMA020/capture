# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os.path as osp
from operator import itemgetter
from typing import Optional, Tuple
import os
import cv2
import time
import torch

import torch.multiprocessing as mp
from mmengine import Config, DictAction
from collections import deque
from mmaction.apis import inference_recognizer, init_recognizer
from mmaction.visualization import ActionVisualizer
stack2 = deque(maxlen=75)
stack1 = deque(maxlen=225)
from queue import Empty
from ultralytics import YOLO
import numpy as np
from pyfirmata import Arduino,SERVO,util
from time import sleep
frame_counter=0
model = YOLO(os.path.expanduser('~/Downloads/P_1920_31_4.pt'))
port = '/dev/ttyACM0'
pin= 10
board=Arduino(port)
board.digital[pin].mode=SERVO
flag=0
global pos
pos = 90
def parse_args():
    parser = argparse.ArgumentParser(description='MMAction2 demo')
    #parser.add_argument('config', help='test config file path')
    #parser.add_argument('checkpoint', help='checkpoint file/url')
    #parser.add_argument('video', help='video file/url or rawframes directory')
    #parser.add_argument('label', help='label file')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. For example, '
        "'--cfg-options model.backbone.depth=18 model.backbone.with_cp=True'")
    parser.add_argument(
        '--device', type=str, default='cuda:0', help='CPU/CUDA device option')
    parser.add_argument(
        '--fps',
        default=30,
        type=int,
        help='specify fps value of the output video when using rawframes to '
        'generate file')
    parser.add_argument(
        '--font-scale',
        default=None,
        type=float,
        help='font scale of the text in output video')
    parser.add_argument(
        '--font-color',
        default='white',
        help='font color of the text in output video')
    parser.add_argument(
        '--target-resolution',
        nargs=2,
        default=None,
        type=int,
        help='Target resolution (w, h) for resizing the frames when using a '
        'video as input. If either dimension is set to -1, the frames are '
        'resized by keeping the existing aspect ratio')
    parser.add_argument('--out-filename', default=None, help='output filename')
    args = parser.parse_args()
    return args


def get_output(
    video_path: str,
    out_filename: str,
    data_sample: str,
    labels: list,
    fps: int = 30,
    font_scale: Optional[str] = None,
    font_color: str = 'white',
    target_resolution: Optional[Tuple[int]] = None,
) -> None:
    """Get demo output using ``moviepy``.

    This function will generate video file or gif file from raw video or
    frames, by using ``moviepy``. For more information of some parameters,
    you can refer to: https://github.com/Zulko/moviepy.

    Args:
        video_path (str): The video file path.
        out_filename (str): Output filename for the generated file.
        datasample (str): Predicted label of the generated file.
        labels (list): Label list of current dataset.
        fps (int): Number of picture frames to read per second. Defaults to 30.
        font_scale (float): Font scale of the text. Defaults to None.
        font_color (str): Font color of the text. Defaults to ``white``.
        target_resolution (Tuple[int], optional): Set to
            (desired_width desired_height) to have resized frames. If
            either dimension is None, the frames are resized by keeping
            the existing aspect ratio. Defaults to None.
    """

    if video_path.startswith(('http://', 'https://')):
        raise NotImplementedError

    # init visualizer
    out_type = 'gif' if osp.splitext(out_filename)[1] == '.gif' else 'video'
    visualizer = ActionVisualizer()
    visualizer.dataset_meta = dict(classes=labels)

    text_cfg = {'colors': font_color}
    if font_scale is not None:
        text_cfg.update({'font_sizes': font_scale})

    visualizer.add_datasample(
        out_filename,
        video_path,
        data_sample,
        draw_pred=True,
        draw_gt=False,
        text_cfg=text_cfg,
        fps=fps,
        out_type=out_type,
        out_path=osp.join('demo', out_filename),
        target_resolution=target_resolution)



def main1(queue):
    n=1
    fps = 30
    out = None
    stack1 = deque(maxlen=90)
    fourcc = cv2.VideoWriter_fourcc(*"XVID")  # Use XVID codec
    output_directory = os.path.expanduser("~/buffer")
    os.makedirs(output_directory, exist_ok=True)
    frame_counter = 0
    #video_path = "~/buffer/read.mkv"
    s=time.time()
    width = 1920
    height = 1080
    prediction="ba"
    while True:

        if os.path.getsize(os.path.expanduser("~/buffer/read.mkv")) > 0:
            if (int(time.time() - s) % 8 == 0 and os.path.exists(os.path.expanduser('~/buffer/read.mkv'))):

                print("ba")
                args = parse_args()
                cfg = Config.fromfile(os.path.expanduser('~/MMA_2/c_files/demo_config.py'))
                if args.cfg_options is not None:
                    cfg.merge_from_dict(args.cfg_options)

                # Build the recognizer from a config file and checkpoint file/url
                model = init_recognizer(cfg, os.path.expanduser('~/Downloads/epoch_102_33_T.pth'), device=args.device)
                pred_result = inference_recognizer(model, os.path.expanduser('~/buffer/read.mkv'))

                pred_scores = pred_result.pred_scores.item.tolist()
                score_tuples = tuple(zip(range(len(pred_scores)), pred_scores))
                score_sorted = sorted(score_tuples, key=itemgetter(1), reverse=True)
                top5_label = score_sorted[:5]

                labels = open(os.path.expanduser('~/MMA_2/c_files/label_names.txt')).readlines()
                labels = [x.strip() for x in labels]
                results = [(labels[k[0]], k[1]) for k in top5_label]
                prediction = results[0][0]
                if prediction == "goal":
                    queue[0] = 1
                else :
                    queue[0] = 0


                print("predicted")
                print('The top-5 labels with corresponding scores are:')
                for result in results:
                    print(f'{result[0]}: ', result[1])

                if args.out_filename is not None:

                    if args.target_resolution is not None:
                        if args.target_resolution[0] == -1:
                            assert isinstance(args.target_resolution[1], int)
                            assert args.target_resolution[1] > 0
                        if args.target_resolution[1] == -1:
                            assert isinstance(args.target_resolution[0], int)
                            assert args.target_resolution[0] > 0
                        args.target_resolution = tuple(args.target_resolution)

                    get_output(
                        args.video,
                        args.out_filename,
                        pred_result,
                        labels,
                        fps=args.fps,
                        font_scale=args.font_scale,
                        font_color=args.font_color,
                        target_resolution=args.target_resolution)
                continue
                #time.sleep(1)
        #     else:
        #         queue.put("nien")
        # else:
        #     queue.put("ba")
        else:
            queue[0] = 0
def rotateservo(pin,angle):
    board.digital[pin].write(angle)
    sleep(0.15)

def writer(queue,queue2):
    stack2 = deque(maxlen=45)
    cap=cv2.VideoCapture(0)
    #cap = cv2.VideoCapture(os.path.expanduser('~/catkin_ws/src/urdf_config7/scripts/manc.mp4'))
    #cap2=cv2.VideoCapture("read.mkv")
    n = 0
    fps = 15

    width = 640
    height = 480

    fourcc = cv2.VideoWriter_fourcc(*"XVID")  # Use XVID codec
    output_directory = os.path.expanduser("~/buffer")
    os.makedirs(output_directory, exist_ok=True)
    frame_counter = 0

    s = time.time()
    #prediction="ba"
    stack1 = deque(maxlen=150)

    while True:
        #print("ga")
        ret, frame = cap.read()
        #cv2.imshow("frame",frame)
        cv2.waitKey(1)
        stack1.append(frame)
        stack2.append(frame)
        queue2[:] = torch.from_numpy(frame.transpose(2, 0, 1)).unsqueeze(0).to(torch.uint8).cuda()
        #model.predict(frame, save=True, show=True)
        if (int(time.time() - s) % 3 == 0 and int(time.time() - s) % 8!=0):
            output_filename2 = "read.mkv"
            output_path2 = os.path.join(output_directory, output_filename2)
            out2 = cv2.VideoWriter(output_path2, fourcc, fps, (width, height))
            print("writing")
            for frame2 in stack2:
                out2.write(frame2)
            out2.release()
        try:
            prediction = queue[0]
        except Empty:
            # Handle the case where the queue is empty
            #+print("Queue is empty, no prediction available.")
            prediction = 0
        # Continue with the rest of your program, even if the queue is empty
        # ...
        # Check if prediction is available
        if prediction is not None:
            # Process the prediction
            if (prediction == 1):
                n += 1  # Increment the filename counter
                output_filename = f"{n}.mkv"
                output_path = os.path.join(output_directory, output_filename)
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

                for frame1 in stack1:
                    out.write(frame1)
                out.release()
def control(queue2):
    frame_counter=0
    while True:

        try:
            img = queue2
        except Empty:
            # Handle the case where the queue is empty
            # +print("Queue is empty, no prediction available.")
            img = 0
        # Continue with the rest of your program, even if the queue is empty
        # ...
        # Check if prediction is available
        if img is not None:
            flag=0
            frame_counter +=1
            if frame_counter %5==0:
                img_tensor = img.squeeze().permute(1, 2, 0).cpu().numpy()

                # Ensure pixel values are in the correct range (0 to 255 for uint8)
                img_tensor = np.clip(img_tensor, 0, 255).astype(np.uint8)

                # Convert RGB to BGR
                img_bgr = cv2.cvtColor(img_tensor, cv2.COLOR_RGB2BGR)
                img_bgr2 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

                #cv2.imshow("ksa",img_tensor)
                rows, cols, _ =  img_tensor.shape


                results = model(img_bgr2, imgsz=(1920, 1080), show=True)

                for result in results:
                    boxes = result.boxes  # Boxes object for bbox outputs
                    masks = result.masks  # Masks object for segmentation masks outputs
                    keypoints = result.keypoints  # Keypoints object for pose outputs
                    probs = result.probs  # Pr
                    for res in results:
                        boxes = res.boxes  # get the predicted boxes
                        for box in boxes:
                            # print(box.xywh)
                            if (int(box.cls) == 0):
                                x = int(box.xywh[0][0])
                                y = int(box.xywh[0][1])
                                w = int(box.xywh[0][2])
                                h = int(box.xywh[0][3])
                                i = int(box.cls)
                                print("doing")
                                print(cols)
                                print(x)
                                # if (x < ((cols / 2) + 5) and x>( (cols / 2) - 5)):
                                #     break

                                while (flag == 0):

                                    if (((cols / 2) - 5) < x < ((cols / 2) + 5)):
                                        flag = 1
                                    elif (x < ((cols / 2) + 2)):
                                        pos = pos + 2
                                        rotateservo(10, pos)
                                    elif (x < ((cols / 2) + 2)):
                                        pos = pos - 2
                                        rotateservo(10, pos)


if __name__ == '__main__':
    width = 640
    height = 480
    channels=3
    mp.set_start_method('spawn')
    queue =torch.zeros(10, device='cuda').share_memory_()

    queue2 = torch.zeros((1, 3, 480, 640), dtype=torch.uint8, device='cuda').share_memory_()

    #queue = mp.Queue()
    s = mp.Process(target=main1, args=(queue,))
    m = mp.Process(target=writer, args=(queue,queue2,))
    c = mp.Process(target=control, args=(queue2,))
    m.start()
    s.start()
    c.start()


