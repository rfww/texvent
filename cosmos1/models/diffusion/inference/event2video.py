import os

import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from tqdm import tqdm
import matplotlib.image as mpimg
import glob



def event_img(tmp, height, width):
    img = np.zeros(shape=(3, height, width), dtype=np.float32)
    if len(tmp) !=0:
        x, y, t, p = tmp[:,0],tmp[:,1],tmp[:,2],tmp[:,3]
        # x, y, t, p = tmp['x'], tmp['y'], tmp['t'], tmp['p'].astype(np.uint8)
        for i in range(len(x)):
            if (p[i] > 0):
                img[:,int(y[i]),int(x[i])]=[1,0, 0]
            else:
                img[:,int(y[i]),int(x[i])]=[0,0, 1]
        img = img.transpose(1, 2, 0)
    return np.uint8(img * 255)






def E2VID(path, video_name):
    # height, width = 1080, 1920
    height, width = 704, 1280
    # fps = 30
    fps = 24

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  
    video = cv2.VideoWriter(video_name, fourcc, fps, (width, height))
    for files in tqdm(sorted(glob.glob(path+"/*.npz"))):
        events = np.load(files, allow_pickle=True)['event_data']
        frame = event_img(events, height, width)
        video.write(frame)

    video.release()


if __name__ == "__main__":
    path = r"./generate/simu/ostrich"
    save_path = "generate/"
    video_name = os.path.join(save_path, "ostrich.mp4")
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # height, width = 1080, 1920
    height, width = 704, 1280
    # fps = 30
    fps = 24


    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  
    video = cv2.VideoWriter(video_name, fourcc, fps, (width, height))

    for files in tqdm(os.listdir(path)):
        events = np.load(os.path.join(path, files), allow_pickle=True)['event_data']
        frame = event_img(events, height, width)
        video.write(frame)
    video.release()

