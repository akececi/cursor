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

pathOK = "C:\\Users\\AYBUKE KECECI KANMAZ\\Desktop\\WORK\\KIDNEY_STONES\\AUG_TEST_DATA_512"
test_data_path = "C:\\Users\\AYBUKE KECECI KANMAZ\\Desktop\\WORK\\KIDNEY_STONES\\test\\9"
pic_size = 512

dir_list = os.listdir(test_data_path)

for filename in dir_list:
    im = misc.imread(test_data_path + "\\" + filename)
    im2 = misc.resize(im, dsize=(pic_size, pic_size), interpolation=misc.INTER_CUBIC)
    misc.imwrite(pathOK + "\\" + "9" + "\\" + filename, im2)
