import numpy as np
import cv2 as misc
import os
from tqdm import tqdm
import random

from sklearn import metrics
from sklearn.model_selection import train_test_split

import tensorflow
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.optimizers import SGD

from numpy import argmax
import matplotlib.pyplot as plt

pathOK = "C:\\Users\\AYBUKE KECECI KANMAZ\\Desktop\\WORK\\KIDNEY_STONES\\deneme_data\\5CLASS\\try1000_512_2"

pic_size = 512

cwd = "C:\\Users\\AYBUKE KECECI KANMAZ\\Desktop\\WORK\\KIDNEY_STONES\\deneme_data\\5CLASS\DATA\\"
ffy = [6,2,10,10,10]

ff = ["01", "3", "4", "7", "8"]
kk = 0
kk1 = 1

for f in tqdm(ff):
    dirf = cwd + f
    dir_list = os.listdir(dirf)
    for filename in dir_list:
        im = misc.imread(dirf + "\\" + filename)
        im2 = misc.resize(im, dsize=(pic_size, pic_size), interpolation=misc.INTER_CUBIC)
        
        misc.imwrite(pathOK + "\\" + f + "\\" + filename,im2)
        
        e = ffy[kk]
        for i in range(0, e-1):
            row, col, ch = im2.shape
            mean = 0
            var = 0.1
            sigma = var**0.5
            gauss = np.random.normal(mean,sigma,(row,col,ch))
            gauss = gauss.reshape(row,col,ch)
            noisy = im2 + gauss
            misc.imwrite(pathOK + "\\" + f + "\\" + str(kk1) + "_" + filename, noisy)
            kk1 += 1           
    kk += 1