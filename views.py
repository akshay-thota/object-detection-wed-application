from django.shortcuts import render
from django.template import RequestContext
from django.contrib import messages
from django.http import HttpResponse
from django.core.files.storage import FileSystemStorage
from keras.applications import VGG16
from keras.models import Sequential, Model, load_model
from keras.layers import Conv2D, MaxPooling2D
from keras.layers import Dense, Dropout, Lambda, Activation, Flatten, Input
from keras.preprocessing.image import ImageDataGenerator
from keras.optimizers import Adam, RMSprop, SGD
import matplotlib.pyplot as plt
from keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split
import keras
from sklearn.metrics import accuracy_score
import pickle
import numpy as np
import cv2
import os
import pandas as pd




object_names = ['bicycle', 'cat', 'dog', 'Female', 'Male']
cnn_model = load_model("model/cnn_weights.hdf5")
#function to normalized boxes
def normalizeBoxes(bbox, w, h):
    x_center = ((bbox[2] + bbox[0]) / 2) / w
    y_center = ((bbox[3] + bbox[1]) / 2) / h
    width = (bbox[2] - bbox[0]) / w
    height = (bbox[3] - bbox[1]) / h
    return x_center, y_center, width, height
#function to denormalized boxes
def reverse(bbox, w, h):
    w_half_len = (bbox[2] * w) / 2
    h_half_len = (bbox[3] * h) / 2
    xmin = int((bbox[0] * w) - w_half_len)
    ymin = int((bbox[1] * h) - h_half_len)
    xmax = int((bbox[0] * w) + w_half_len)
    ymax = int((bbox[1] * h) + h_half_len)
    return [int(xmin), int(ymin), int(xmax), int(ymax)]

def getBoxes(box, start):
    xmin = 0
    ymin = 0
    xmax = 0
    ymax = 0
    if start == 0:
        xmin = box[0]
        ymin = box[1]
        xmax = box[2]
        ymax = box[3]
    if start == 1:
        xmin = box[4]
        ymin = box[5]
        xmax = box[6]
        ymax = box[7]
    if start == 2:
        xmin = box[8]
        ymin = box[9]
        xmax = box[10]
        ymax = box[11]
    if start == 3:
        xmin = box[12]
        ymin = box[13]
        xmax = box[14]
        ymax = box[15]
    if start == 4:
        xmin = box[12]
        ymin = box[13]
        xmax = box[14]
        ymax = box[15]    
    return xmin, ymin, xmax, ymax

def getLabel(labels, dup):
    label = ""
    for i in range(len(labels)):
        if labels[i] == 1 and i not in dup:
            dup.append(i)
            label = object_names[i]
            break
    return label    
            
#function to add box to predicted labels
def addBox(img, box, labels):
    dup = []
    for j in range(len(labels)):
        if labels[j] != 10:
            xmin, ymin, xmax, ymax = getBoxes(box, j)
            xmin, ymin, xmax, ymax = reverse([xmin, ymin, xmax, ymax], 128, 128)
            print(str(labels[j])+" "+str(xmin)+" "+str(ymin)+" "+str(xmax)+" "+str(ymax))
            if xmin > 0 and ymin > 0 and xmax > 0 and ymax > 0:
                label = getLabel(labels, dup)
                cv2.rectangle(img, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (0,0,255), 1, 1)
                cv2.putText(img, label, (int(xmin), int((ymax)-10)),  cv2.FONT_HERSHEY_SIMPLEX,0.7, (0, 0, 255), 2)

#function to detect and predict objects
def predict(image_path):
    global cnn_model
    img = cv2.imread(image_path)#read test image
    img = cv2.resize(img, (128, 128))#Resize image
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img1 = img.reshape(1,128,128,3)
    img1 = img1.astype('float32')
    img1 = img1/255
    predict_value = cnn_model.predict(img1)#perform prediction on test data using cnn model
    predict = predict_value[0]#get bounding boxes
    box = predict[0]
    predicted_label = predict_value[1][0]
    predicted_labels = np.where(predicted_label > 0.05, 1, 0)
    img = cv2.imread(image_path)#read test image
    img = cv2.resize(img, (128, 128))#Resize image
    dup = []
    addBox(img, box, predicted_labels)
    img = cv2.resize(img, (300, 300))
    return img

def index(request):
    if request.method == 'GET':
       return render(request, 'index.html', {})

def Recognized(request):
    if request.method == 'POST':
        myfile = request.FILES['t1']
        if os.path.exists("ObjectDetectApp/static/img.jpg"):
            os.remove("ObjectDetectApp/static/img.jpg")        
        fs = FileSystemStorage()
        filename = fs.save('ObjectDetectApp/static/img.jpg', myfile)
        img = predict('ObjectDetectApp/static/img.jpg')
        cv2.imshow("Detected Object Output", img)
        cv2.waitKey(0)
        context= {'data':""}
        return render(request, 'index.html', context)       

