#!/usr/bin/env python3
import pdb
import os
import sys
#sys.path.append(str(os.path.dirname(__file__))+"/ESPNet/test/")
sys.path.append(os.path.expanduser("~/bhatt_pid/ESPNet/test/"))
import time
import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
import cv2
from airsim_ros_pkgs.msg import VelCmd
import matplotlib.pyplot as plt
import gc
import numpy as np
import torch
import math
from torch.autograd import Variable
from cv_bridge import CvBridge
import Model as Net

import timeit
from tf.transformations import euler_from_quaternion
#from seg_test2 import LidarTest as ld
global flag
flag=1
torch.cuda.empty_cache()
intialTracbarVals = [152,364,10,531]
curveList = []
avgVal= 10
rospy.init_node("bhatt_pid")
start = timeit.timeit()
#t2=0
thres_dist = 10 
time_incr = .01

a=[]
b=[]

frame_count=0
start_time=time.time()
def distance(pos , a, b):
    
    v1 = a - pos 
    v2 = b - pos
    magnitude = np.linalg.norm(v2)
    v2 = v2/magnitude
    sp = np.dot(v1,v2)
    v2*sp
    v2 + pos
    distance = np.linalg.norm(v1-v2)
    return distance

def nothing(a):
    pass
def initializeTrackbars(intialTracbarVals,wT=1000, hT=560):
    cv2.namedWindow("Trackbars")
    cv2.resizeWindow("Trackbars", 360, 240)
    cv2.createTrackbar("Width Top", "Trackbars", intialTracbarVals[0],wT//2, nothing)
    cv2.createTrackbar("Height Top", "Trackbars", intialTracbarVals[1], hT, nothing)
    cv2.createTrackbar("Width Bottom", "Trackbars", intialTracbarVals[2],wT//2, nothing)
    cv2.createTrackbar("Height Bottom", "Trackbars", intialTracbarVals[3], hT, nothing)
def valTrackbars(wT=1000, hT=560 ):
    widthTop = cv2.getTrackbarPos("Width Top", "Trackbars")
    heightTop = cv2.getTrackbarPos("Height Top", "Trackbars")
    widthBottom = cv2.getTrackbarPos("Width Bottom", "Trackbars")
    heightBottom = cv2.getTrackbarPos("Height Bottom", "Trackbars")
    points = np.float32([(widthTop, heightTop), (wT-widthTop, heightTop),
                      (widthBottom , heightBottom ), (wT-widthBottom, heightBottom)])
    return points


def drawPoints(img, points):
    for x in range(4):
        cv2.circle(img, (int(points[x][0]), int(points[x][1])), 15, (0, 0, 255), cv2.FILLED)
    return img

def warpImg(img,points,w,h,inv = False):
    pts1 = np.float32(points)
    pts2 = np.float32([[0,0],[w,0],[0,h],[w,h]])
    if inv:
        matrix = cv2.getPerspectiveTransform(pts2, pts1)
    else:
        matrix = cv2.getPerspectiveTransform(pts1,pts2)
    imgWarp = cv2.warpPerspective(img,matrix,(w,h))
    return imgWarp
def getHistogram(img, minPer=0.25, display=False, region=1):
    if region == 1:
        histValues = np.sum(img, axis=0)
    else:
        histValues = np.sum(img[img.shape[0] // region:, :], axis=0)

        # print(histValues)
    maxValue = np.max(histValues)
    minValue = minPer * maxValue

    indexArray = np.where(histValues >= minValue)
    basePoint = int(np.average(indexArray))
    # print(basePoint)

    if display:
        imgHist = np.zeros((img.shape[0], img.shape[1], 3), np.uint8)
        for x, intensity in enumerate(histValues):
            cv2.line(imgHist, (int(x), int(img.shape[0])), (int(x), int(img.shape[0] - intensity // 255 // region)),(255, 0, 255), 1)

            cv2.circle(imgHist, (basePoint, img.shape[0]), 20, (0, 255, 255), cv2.FILLED)
        return basePoint, imgHist

    return basePoint

class trail_follower:
    def __init__(self):
        print("dawdfF")
        self.t2=0
        #self.start = timeit.timeit()
        self.img_size = None
        self.img_tensor = None
        self.img_variable = None
        self.img_out = None
        self.classMap_numpy = None
        self.classMap_numpy_color = None
        self.classMap_numpy_color_eroded = None
        self.img_orig = None
        self.overlayed = None
        self.kernel = None
        self.up = None
        self.thres_dist = 10 
        self.time_incr = .01
        self.mem_clearning_iterations = 10
        self.iteration = 0
        self.rate = rospy.Rate(20)
        
        self.image_sub = rospy.Subscriber("/airsim_node/SimpleFlight/color/Scene", Image, callback = self.image_cb)
        #self.image_sub2 = rospy.Subscriber("/airsim_node/SimpleFlight/segmentation/Scene", Image, callback = self.image_cb)
        self.detection_uneroded_pub = rospy.Publisher("/uneroded", Image, queue_size=1)
        self.detection_image_pub = rospy.Publisher("/detections", Image, queue_size=1)
        self.detection_mask_pub = rospy.Publisher("/masks", Image, queue_size=1)
        self.altitude_sub = rospy.Subscriber("/airsim_node/SimpleFlight/odom_local_ned", Odometry, callback = self.altitude_cb, queue_size=1, buff_size=2**24)
        self.local_vel_pub = rospy.Publisher("/airsim_node/SimpleFlight/vel_cmd_body_frame", VelCmd, queue_size=10)
        self.bridge = CvBridge()

        self.image = Image()
        self.alt = Odometry()
        self.cmd_vel = VelCmd()

        self.model = Net.ESPNet(20, 2, 5)
        #self.model.load_state_dict(torch.load(str(os.path.dirname(__file__))+"/ESPNet/pretrained/decoder/espnet_p_2_q_5.pth"))
        self.model.load_state_dict(torch.load(os.path.expanduser("~/bhatt_pid/ESPNet/pretrained/decoder/espnet_p_2_q_5.pth")))
        self.model.cuda()
        self.mean = [72.3923111, 82.90893555, 73.15840149]
        self.std = [45.3192215, 46.15289307, 44.91483307]
        self.pallete = [
           [128, 64, 128],
           [244, 35, 232],
           [70, 70, 70],
           [102, 102, 156],
           [190, 153, 153],
           [153, 153, 153],
           [250, 170, 30],
           [220, 220, 0],
           [107, 142, 35],
           [152, 251, 152],
           [70, 130, 180],
           [220, 20, 60],
           [255, 0, 0],
           [0, 0, 142],
           [0, 0, 70],
           [0, 60, 100],
           [0, 80, 100],
           [0, 0, 230],
           [119, 11, 32],
           [0, 0, 0]
        ]
        self.kp = 1.5
        self.ki = 0.005
        self.kd = 1.0
        self.height_setp = -4
        self.cumulative_right = 0 # for ki
        self.prev_right = 0 # For kd
        self.cm = 0

    def image_cb(self,msg):
        self.image = msg

    def altitude_cb(self,msg):
        self.alt = msg

    # def turn_decision(self, mask):
    #     whites = np.count_nonzero(mask, axis=0)
        
    #     def convolved(whites, percent_convolution):
    #         i = 0 
    #         percent_size = percent_convolution
    #         a = [] 
    #         while i+int(len(whites)*percent_size*0.005) < len(whites): 
    #             a.append(np.mean(whites[i:i+int(len(whites)*percent_size*0.005)])) 
    #             i += int(len(whites)*percent_size*0.005) 
    #         a = np.array(a) 
    #         a = ((a/a.max())*len(a)).astype(np.int)
    #         return a
        
    #     whites = convolved(whites, 5)
    #     whites_min = np.where(whites < whites.min()+(whites.max() - whites.min())*0.15)[0]
    #     whites_max = np.where(whites > whites.max()-(whites.max() - whites.min())*0.3)[0]
    #     flag = False
    #     for mins in whites_min:
    #         for max_i in range(len(whites_max)-1):
    #             if whites_max[max_i] < mins and whites_max[max_i+1] > mins:
    #                 print(f"Gotcha at min: {mins} maxs: ({whites_max[max_i+1]}, {whites_max[max_i]})")
    #                 return True

    def detect(self):
        
        self.image = rospy.wait_for_message("/airsim_node/SimpleFlight/color/Scene", Image, timeout=None)
        self.alt = rospy.wait_for_message("/airsim_node/SimpleFlight/odom_local_ned", Odometry, timeout=None)
        flag1=0
        flag3=0
        t4=0
        frame_count=0
        start_time=0
        while(not rospy.is_shutdown()):
            global flag
            #start = timeit.timeit()
            
            cv_image = self.bridge.imgmsg_to_cv2(self.image, "rgb8")

             
            img = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)
            #cv2.imshow("dawd",img) 
            self.img_size = img.shape
            self.img_orig = np.copy(img)

            img = img.astype(np.float32)
            for j in range(3):
                img[:, :, j] -= self.mean[j]
            for j in range(3):
                img[:, :, j] /= self.std[j]


            img /= 255
            img = img.transpose((2, 0, 1))
            self.img_tensor = torch.from_numpy(img)
            
            self.img_tensor = torch.unsqueeze(self.img_tensor, 0)  # add a batch dimension
            self.img_variable = Variable(self.img_tensor, volatile=True)
            self.img_variable = self.img_variable.cuda()
            self.img_out = self.model(self.img_variable)
            # self.up = torch.nn.Upsample(scale_factor=8, mode='bilinear')
            # self.img_out = self.up(self.img_out)

            self.classMap_numpy = self.img_out[0].max(0)[1].byte().cpu().data.numpy()
            self.classMap_numpy = cv2.resize(self.classMap_numpy, (self.img_size[1], self.img_size[0]))
            self.classMap_numpy_color = np.zeros(self.img_size, dtype=np.uint8)
            self.classMap_numpy_color[self.classMap_numpy == 0] = [255, 255, 255]
            self.classMap_numpy_color[self.classMap_numpy != 0] = [0, 0, 0]

        

            # for idx in range(len(self.pallete)):
            #     [r, g, b] = self.pallete[idx]
            #     if idx == 0:
            #         self.classMap_numpy_color[self.classMap_numpy == idx] = [255, 255, 255]
            #     else: 
            #         self.classMap_numpy_color[self.classMap_numpy == idx] = [0, 0, 0]
            self.kernel = np.ones((7, 7), np.uint8)
            self.classMap_numpy_color_eroded = cv2.erode(self.classMap_numpy_color, self.kernel)
#            self.img_orig = self.img_orig.astype(np.float64)
            # self.classMap_numpy_color = self.classMap_numpy_color.astype(np.float64)
            # self.overlayed = cv2.addWeighted(self.img_orig.astype(np.float64), 0.5, self.classMap_numpy_color.astype(np.float64), 0.5, 0).astype(np.uint8)
            mask = (self.classMap_numpy_color == [255, 255, 255]).all(axis=2)
            segmented_mask_uint8 = np.uint8(mask) * 255
            
            # Display the cropped image
            cv2.imshow("Cropped Image",  segmented_mask_uint8)
            cv2.waitKey(1)
            frame_count+=1
            et=time.time()-start_time
            if  et >=1:

                fps=frame_count/et
                print(fps,"fps")
                frame_count=0
                start_time=time.time()
            imeg2=segmented_mask_uint8.copy()
            imeg2 = cv2.cvtColor(imeg2, cv2.COLOR_GRAY2BGR)
            imgResult=imeg2.copy()
            frame = drawPoints(imeg2, valTrackbars())
            frame2 = warpImg(segmented_mask_uint8, valTrackbars(), 1000, 560)
            gray_image = frame2.copy()

        # Get the height and width of the image
            height, width = gray_image.shape
            black_image = np.zeros((height, width), dtype=np.uint8)

            # Define the number of sections
            num_sections = 20

            # Calculate the width of each section
            section_height = height // num_sections
            section_width = width // num_sections

            # Loop through each section


            flag1=0   # Loop through each contour
            for i in range(num_sections):
                # Define the x-coordinates of the current section
                start_y = i * section_height
                end_y = start_y + section_height

                # Get the current section from the image
                section = gray_image[start_y:end_y,:]


                # Find contours of black pixels in the section
                contours, _ = cv2.findContours(section, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                

                for contour in contours:
                    # Calculate the area of the contour
                    area = cv2.contourArea(contour)

                    # Check if the area is greater than 2000
                    if area > 5000:

                        # Find the bounding rectangle of the contour
                        x, y, w, h = cv2.boundingRect(contour)
                        # print(w)
                        # print(h)
                        # if (i==18 and flag1==0):
                        #     cv2.line(black_image, (x + w // 2, start_y + y), (x + w // 2, start_y + y + h), (0, 0, 0), 12)
                        #     a=x+w//2
                        #     b=start_y+y
                            
                        #     if (x<300 and x+w//2 >300 and x+w//2 <  600  ):
                        #         flag1=0
                        #     else:
                        #         flag1=1
                        if w > h:
                            #cv2.line(gray_image, (x + w // 2, start_y + y), (x + w // 2, start_y + y + h), (0, 0, 0), 12)
                            
                            cv2.rectangle(black_image, ( x, start_y +y), (x + w, start_y + y + h), (255, 255,255), -1)
                        # Draw a vertical line at the center of the bounding rectangle

           
            
            pos = np.zeros(2)

            middlePoint, imgHist = getHistogram(black_image, display=True, minPer=0.9, region=4)
            curveAveragePoint, imgHist = getHistogram(black_image, display=True, minPer=0.9)
            curveRaw = curveAveragePoint - middlePoint
            
            curveList.append(curveRaw)
            if len(curveList) > avgVal:
                curveList.pop(0)
             
            curve = int(sum(curveList) / len(curveList))
            # print(curveList)
            if display != 0:
                imgInvWarp = warpImg(black_image, valTrackbars(), wT, hT, inv=True)
                imgInvWarp = cv2.cvtColor(imgInvWarp, cv2.COLOR_GRAY2BGR)
                imgInvWarp[0:hT // 3, 0:wT] = 0, 0, 0
                imgLaneColor = np.zeros_like(imeg2)
                imgLaneColor[:] = 0, 255, 0
                imgLaneColor = cv2.bitwise_and(imgInvWarp, imgLaneColor)
                imgResult = cv2.addWeighted(imgResult, 1, imgLaneColor, 1, 0)
                midY = 512
                cv2.putText(imgResult, str(curve), (wT // 2 - 80, 85), cv2.FONT_HERSHEY_COMPLEX, 2, (255, 0, 255), 3)
                cv2.line(imgResult, (wT // 2, midY), (wT // 2 + (curve * 3), midY), (255, 0, 255), 5)
                cv2.line(imgResult, ((wT // 2 + (curve * 3)), midY - 25), (wT // 2 + (curve * 3), midY + 25), (0, 255, 0),
                        5)
                for x in range(-30, 30):
                    w = wT // 20
                    cv2.line(imgResult, (w * x + int(curve // 50), midY - 10),
                            (w * x + int(curve // 50), midY + 10), (0, 0, 255), 2)
                # fps = cv2.getTickFrequency() / (cv2.getTickCount() - timer);
                # cv2.putText(imgResult, 'FPS ' + str(int(fps)), (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (230, 50, 50), 3);
                # if display == 2:
                #     imgStacked = utlis.stackImages(0.7, ([img, imgWarpPoints, imgWarp],
                #                                          [imgHist, imgLaneColor, imgResult]))
                #     cv2.imshow('ImageStack', imgStacked)
            if display == 1:
                cv2.imshow('Resutlt', imgResult)
            save_images=False
            # #### NORMALIZATION
            # curve = curve / 100
            # if curve > 1: curve = 1
            # if curve < -1: curve = -1
            #cv2.imshow("draw", frame)
            cv2.waitKey(1)
            #cv2.imshow("drw", black_image)
            cv2.waitKey(1)
            #time.sleep(0.2)
            for i in range(num_sections):
            # Define the x-coordinates of the current section
                start_y = i * section_height
                end_y = start_y + section_height

                # Get the current section from the image
                sections = black_image[start_y:end_y,:]


                # Find contours of black pixels in the section
                contours, _ = cv2.findContours(sections, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                

                for contour in contours:
                    # Calculate the area of the contour
                    area = cv2.contourArea(contour)

                    # Check if the area is greater than 2000
                    if area > 5000:

                        # Find the bounding rectangle of the contour
                        x, y, w, h = cv2.boundingRect(contour)
                        # print(w)
                        # print(h)
                        if (i==2 and (time.time()-t4 >16) ):
                            if ((x < 100 and x+w//2 > 300 and x+w//2 < 600) or (x+w > 800 and x+w//2 > 300 and x+w//2 < 600)):
                                decision = 'g'
                                print("Resetting decision")
                                while decision != 'r' or decision != 'l' or decision != 's':
                                    t4=time.time()
                                    print("Right/left/straight? (r/l/s): ")
                                    decision = input()
                                    
                                    if decision == 'r':
                                        flag3=1
                                        break
                                    elif decision == 'l':
                                        flag3=2
                                        break
                                    elif decision == 's':
                                        flag3=0
                                        save_images=True
                                        break
                                    else:
                                        print("Please choose a valid decision")
                            else :
                                flag3=0
                                 
                                 
                                
                               
                            
                           
                                
                        if save_images:
                            import datetime
                            timestamp ="images"
                            cv2.imwrite(f"rgb_{timestamp}.png", cv2.resize(self.img_orig , (1920, 1080)))
                            cv2.imwrite(f"segmented_{timestamp}.png", cv2.resize(segmented_mask_uint8, (1920, 1080)))
                            cv2.imwrite(f"processed_{timestamp}.png", cv2.resize(black_image, (1920, 1080)))
                            save_images = False
                            print("Images saved!")
                        if (i==15 and flag1==0):

                            # if x < 50 and x+w//2 > 300 and x+w//2 < 600 and x+w>950 :
                            #     if flag3==0:
                            #         a=x+w//2 
                            #     elif flag3==1:
                            #         a=x+(3*w//4)
                            #     else:
                            #         a=x+w//4

                            if x < 50 and x+w//2 > 300 and x+w//2 < 600  :
                                if flag3== 2 :
                                    a=x+w//4
                                else :
                                    a=x+(3*w//4)
    

                            elif x+w > 950 and x+w//2 > 300 and x+w//2 < 600  :
                                if flag3==1:
                                    a=x+(3*w//4)
                                else:
                                    a=x+w//4
                            else:
                                a=x+w//2    
                    
                            cv2.line(black_image, (a, start_y + y), (a, start_y + y + h), (0, 0, 0), 12)
                            b=start_y+y
                            flag1=1   
            cv2.imshow("Swd", black_image)
           # print(flag3 , "flag3 ")  
                            
                            



            #print(curve)


            # isturn = False
            # isturn = self.turn_decision(mask)
            # if isturn:
            #     cmd_vel = VelCmd() 
            #     decision = 'g'
            #     print("Resetting decision")
            #     while decision != 'r' or decision != 'l' or decision != 's':
            #         print("Right/left/straight? (r/l/s): ")
            #         decision = input()
            #         prev_time = time.time()
            #         if decision == 'r':
            #             cmd_vel.twist.angular.z = 0.5
            #             while time.time() - prev_time < 2:
            #                 self.local_vel_pub.publish(cmd_vel) 
            #             break
            #         elif decision == 'l':
            #             cmd_vel.twist.angular.z = -0.5
            #             while time.time() - prev_time < 2:
            #                 self.local_vel_pub.publish(cmd_vel) 
            #             break
            #         elif decision == 's':
            #             cmd_vel.twist.linear.x = 2
            #             while time.time() - prev_time < 2:
            #                 self.local_vel_pub.publish(cmd_vel) 
            #             break
            #         else:
            #             print("Please choose a valid decision")
    

####### Calculate Bhattacharya distance and mean shift #######
            # points = np.array([[mask.shape[1], mask.shape[0]], [0, mask.shape[0]], [int(mask.shape[1]/2), int(mask.shape[0]/2)]])
            # ideal_horizon = np.zeros(mask.shape)
            # cv2.fillPoly(ideal_horizon, pts=[points], color=255)

            # distribution_ideal = np.count_nonzero(ideal_horizon, axis=0)
            # distribution_ideal = distribution_ideal/distribution_ideal.sum()
            # distribution_actual = np.count_nonzero(mask, axis=0)
            # distribution_actual = distribution_actual/distribution_actual.sum()
            # indices = np.ogrid[[slice(0, i) for i in distribution_ideal.shape]][0] + 1
            # distribution_bhatt = (distribution_ideal*distribution_actual)**0.5
            # mean_bhatt = ((distribution_bhatt*indices).sum())/(distribution_bhatt.sum())
            # distance_bhatt = (-1)*np.log(mean_bhatt)
            # right = np.arctan((-1)*(int(distribution_bhatt.shape[0]/2)-mean_bhatt))
            # print(right)
            # right = right/10.0
            




            end = timeit.timeit()
            elapsed_time = end - start  #elapsed time          
            # right=curve
            d=560-b
            if a > 500 :
                c=a-500
                if c==0:
                    right=0
                else:

                    angle=np.arctan(d/c)
                    right=0.085*(1.57-angle)
            else  :
                c=a-500
                if c==0:
                    right=0
                else:

                    angle=np.arctan(d/c)
                    right=-0.085*(1.57-angle)   

            print(right)
            # if(self.cumulative_right > 10 or self.cumulative_right < -10):
            #     self.cumulative_right = 0
            # else:
            #     self.cumulative_right += right
            self.cumulative_right += right
           # print("cum_right:",self.cumulative_right)
            right = (self.kp*right + self.ki*(self.cumulative_right + right) + self.kd*(right - self.cm))
            self.cm = right
            # print("right",right)
            


            
        #chekcing the distance
        #100 pix = 1 m
            # def find_b(right):
            #     f = np.array([math.sin(right) , math.cos(right)])
            #     b = 0.2 * f 
            #     return b 
            # b = find_b(right)
            # curr_dist = distance(pos , a , b)
            #print(curr_dist)
            # if(curr_dist > thres_dist):
                
            # orientation_q = self.alt.pose.pose.orientation
            # orientation_list = [orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w]
            # (roll, pitch, yaw) = euler_from_quaternion(orientation_list)

            # # Now you have the yaw value
            # print("Yaw:", yaw)

            error = (self.height_setp - self.alt.pose.pose.position.z)
            self.cmd_vel.twist.linear.z = error
            
           # print("error",error)
            # while(right < -0.8 and flag==0):
            #     ti=time.time()
                
            #     while (flag==0):
            #         if (time.time()-ti<2):
                        
            #             #self.cmd_vel.twist.linear.x = 1
            #             self.cmd_vel.twist.angular.z = -0.75
            #             error = (self.height_setp - self.alt.pose.pose.position.z)
            #             self.cmd_vel.twist.linear.z = error
                    
                    
            #         if (time.time()-ti>2):
            #             flag=1
            #             self.t2=time.time()
            #         self.local_vel_pub.publish(self.cmd_vel) 
            # if (time.time()-self.t2 < 2 or error < -2 ):
            #     flag=1
            # else :
            #     flag=0   
   
                
       
####### Publish roll and yaw commands #######
           
                

            
            self.cmd_vel.twist.linear.x = 2
            self.cmd_vel.twist.angular.z = right

#             img_size = (500, 200)
# #            uneroded_cv2 = self.classMap_numpy_color[:,:,0].astype(np.uint8)
# #            uneroded_ros = self.bridge.cv2_to_imgmsg(cv2.resize(uneroded_cv2, img_size), encoding="mono8")
# #            self.detection_uneroded_pub.publish(uneroded_ros)
#             overlays = self.bridge.cv2_to_imgmsg(cv2.resize(self.overlayed, img_size), encoding="rgb8")
#             self.detection_image_pub.publish(overlays)
#            masked = self.bridge.cv2_to_imgmsg(cv2.resize(mask, img_size), encoding="mono8")
#            self.detection_mask_pub.publish(masked)
            
            
            
            self.local_vel_pub.publish(self.cmd_vel) 
            
#            rospy.loginfo(f"Inference time: {1/(time.time() - self.prev_time)} Hz")
#            self.prev_time = time.time()
            self.iteration += 1
            if self.iteration % self.mem_clearning_iterations == 0:
                gc.collect()
                torch.cuda.empty_cache()
display=1

mean = [72.3923111, 82.90893555, 73.15840149]
std = [45.3192215, 46.15289307, 44.91483307]
wT=1000
hT=560
initializeTrackbars(intialTracbarVals)   
trail_follower = trail_follower()
trail_follower.detect()
rospy.spin()
gc.collect()
torch.cuda.empty_cache()
