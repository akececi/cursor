import numpy as np
import cv2 as misc
import os

import tensorflow

from tensorflow.keras import regularizers
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.layers import BatchNormalization

from matplotlib import pyplot
from sklearn.model_selection import train_test_split

import numpy as np
import tensorflow as tf
from tensorflow import keras

# Display
# from IPython.display import Image, display
import matplotlib.cm as cm

from numpy import argmax
from sklearn import metrics
import matplotlib.pyplot as plt
from tqdm import tqdm
import pdb

data_dir_t = "C:\\Users\\AYBUKE KECECI KANMAZ\\Desktop\\WORK\\KIDNEY_STONES\\deneme_data\\5CLASS\\try1000_512_2"
data_dir_v = "C:\\Users\\AYBUKE KECECI KANMAZ\\Desktop\\WORK\\KIDNEY_STONES\\deneme_data\\5CLASS\\try1000_512_2"
img_height = 512
img_width = 512
# pic_size = 1000
BATCH_SIZE = 30
IMG_SIZE = [img_height, img_width]

# physical_devices = tf.config.experimental.list_physical_devices('GPU')
# if len(physical_devices) > 0:
#   tf.config.experimental.set_memory_growth(physical_devices[0], True)

# model = VGG16(include_top=False, input_shape=(img_height, img_width, 3))
# for layer in model.layers:
# layer.trainable = False

# add new classifier layers
num_classes = 5
# flat1 = Flatten()(model.layers[-1].output)
# class1 = Dense(1024, activation='relu')(flat1)
# output = Dense(num_classes)(class1)
# define new model
# model = Model(inputs=model.inputs, outputs=output)

train_ds = tf.keras.utils.image_dataset_from_directory(data_dir_t, validation_split=0.2, subset='training',
                                                       shuffle=True,
                                                       color_mode='rgb', batch_size=BATCH_SIZE, image_size=IMG_SIZE,
                                                       seed=324893)

valid_ds = tf.keras.utils.image_dataset_from_directory(data_dir_t, validation_split=0.2, subset='validation',
                                                       shuffle=True,
                                                       color_mode='rgb', batch_size=BATCH_SIZE, image_size=IMG_SIZE,
                                                       seed=324893)

# normalization_layer = tf.keras.layers.Rescaling(1./255)
# train_ds = train_ds.map(lambda x, y: (preprocess_input(x), y))
# valid_ds = valid_ds.map(lambda x, y: (preprocess_input(x), y))

# labels = 'inferred', label_mode='categorical',
# for image_batch, labels_batch in train_ds:
#    print(image_batch.shape)
#    print(labels_batch.shape)
#    break
# class_names = train_ds.class_names
# print(class_names)

# normalization_layer = tf.keras.layers.Rescaling(1./255)
# normalized_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
# image_batch, labels_batch = next(iter(normalized_ds))

# model = Sequential()
# model.add(Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_uniform', input_shape=(pic_size, pic_size, 1)))
# model.add(MaxPooling2D((2, 2)))
# model.add(Flatten())
# model.add(Dense(100, activation='relu', kernel_initializer='he_uniform'))
# model.add(Dense(2, activation='softmax'))
# compile model
# opt = SGD(learning_rate=0.01, momentum=0.9)
# model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])
# model.summary()

# AUTOTUNE = tf.data.AUTOTUNE
# train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
# val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)


# num_classes = 2

model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1. / 255),
    tf.keras.layers.Conv2D(32, 3, activation='relu', kernel_initializer='he_uniform',
                           input_shape=(img_height, img_width, 3)),
    tf.keras.layers.Conv2D(32, 3, activation='relu', kernel_initializer='he_uniform'),
    # tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),
    # tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Conv2D(64, 3, activation='relu', kernel_initializer='he_uniform'),
    # tf.keras.layers.BatchNormalization(),
    # tf.keras.layers.Dropout(0.25),
    # tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation='relu', kernel_initializer='he_uniform'),
    # tf.keras.layers.BatchNormalization(),
    # tf.keras.layers.Dropout(0.25),
    tf.keras.layers.MaxPooling2D((2, 2)),
    # tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Conv2D(128, 3, activation='relu', kernel_initializer='he_uniform'),
    tf.keras.layers.Conv2D(128, 3, activation='relu', kernel_initializer='he_uniform'),
    # tf.keras.layers.Conv2D(128, 3, activation='relu', kernel_initializer='he_uniform'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    # tf.keras.layers.Conv2D(256, 3, activation='relu', kernel_initializer='he_uniform'),
    # tf.keras.layers.Conv2D(256, 3, activation='relu', kernel_initializer='he_uniform'),
    # tf.keras.layers.Conv2D(256, 3, activation='relu', kernel_initializer='he_uniform'),
    # tf.keras.layers.MaxPooling2D((2,2)),
    # tf.keras.layers.Conv2D(256, 3, activation='relu', kernel_initializer='he_uniform'),
    # tf.keras.layers.Conv2D(256, 3, activation='relu', kernel_initializer='he_uniform'),
    # tf.keras.layers.MaxPooling2D((2,2)),
    # tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Flatten(),
    # tf.keras.layers.Dense(500, activation='relu', kernel_initializer='he_uniform'), #, kernel_regularizer=regularizers.l2(l=0.01)
    tf.keras.layers.Dense(512, activation='relu', kernel_initializer='he_uniform'),
    # tf.keras.layers.Dense(20, activation='relu', kernel_initializer='he_uniform'),
    # tf.keras.layers.BatchNormalization(),
    # tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(num_classes)
])

opt = SGD(learning_rate=0.001, momentum=0.9)
model.compile(
    optimizer=opt,
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy'])

history = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=15
)

# plot loss
pyplot.subplot(211)
pyplot.title('Cross Entropy Loss')
pyplot.plot(history.history['loss'], color='blue', label='train')
pyplot.plot(history.history['val_loss'], color='orange', label='test')
#
print("LOSS" + "#" * 50)
print(history.history['loss'])
print("VAL_LOSS" + "#" * 50)
print(history.history['val_loss'])
##
# plot accuracy
pyplot.subplot(212)
pyplot.title('Classification Accuracy')
pyplot.plot(history.history['accuracy'], color='blue', label='train')
pyplot.plot(history.history['val_accuracy'], color='orange', label='test')
#
print("ACCURACY" + "#" * 50)
print(history.history['accuracy'])
print("VAL_ACCURACY" + "#" * 50)
print(history.history['val_accuracy'])
##
pyplot.show()
# save plot to file
pyplot.savefig('kidney_class_plot_191224.png')
pyplot.close()

model.save('cnn_kidney_01_191224.h5')