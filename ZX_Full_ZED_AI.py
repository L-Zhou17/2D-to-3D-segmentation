import sys
import io_ZED as zed
import time
import matplotlib.pyplot as plt
import cv2 as cv
from ultralytics import YOLO
import os
from skimage import io
import scipy.io
from IO_AIA import xy2mask, io_2Dseg3DRGB, ExG_seg
import open3d as o3d
import numpy as np
from skimage.transform import resize

model = YOLO('Config-YOLO/seg1107.pt')
results = model('test2.png')
print('- '*10)

root = 'data/'
cam = zed.ZED_Cam()
cam.openCam()
camera_model = cam.camera.get_camera_information().camera_model
while True:
    cam.getData()
    img0 = cam.left_img.get_data()
    img1 = cv.resize(img0, (640, 360))
    cv.imshow('Capture: q, Exit: s', img1)

    fg = cv.waitKey(5)
    if(fg==ord('q')):
        fn = time.strftime('%Y%m%d%H%M%S',time.localtime(time.time()))
        fn = time.strftime('%Y%m%d%H%M%S',time.localtime(time.time()))
        cam.saveData('FullTest/', fn)
        D_3Dmat = cam.point_cloud.get_data()
        cam.closeCam()
        break
print('----')
img_path = 'FullTest/' + fn + '.png'
img = io.imread(img_path)
#### YOLO
t1 = time.time()
results = model(img_path)
t2 = time.time()
results[0].plot()
#### YOLO
geometries = []
#### 2D-3D, ExG + mask
masks = results[0].masks.data.cpu().numpy()
num_plant_bkg, height, width = masks.shape
t3 = time.time()
mask_exg = ExG_seg(img)
for i in range(0, num_plant_bkg):
    mask = masks[i]
    resized_mask = resize(mask, (1080, 1920))
    resized_mask = (resized_mask > 0.5).astype(np.uint8)
    temp = mask_exg * resized_mask * ~np.isnan(D_3Dmat[:,:,0])  # final mask of the curent plant
    [xyz_list, ann_list] = io_2Dseg3DRGB(D_3Dmat, temp, i+1)
    pcd = o3d.geometry.PointCloud()
    points = xyz_list
    pcd.points = o3d.utility.Vector3dVector(points)

    color = np.ones(points.shape)
    rand_color = np.random.random(3)
    color[:,0] = color[:,0]*rand_color[0]
    color[:,1] = color[:,1]*rand_color[1]
    color[:,2] = color[:,2]*rand_color[2]
    pcd.colors = o3d.utility.Vector3dVector(color)

    geometries.append(pcd)
t4 = time.time()
t_YOLO = round(t2-t1,3)
t_2D3D = round(t4-t3,3)
#### 2D-3D, ExG + mask
print('num='+str(num_plant_bkg))
print('t_YOLO='+str(t_YOLO))
print('t_2D3D='+str(t_2D3D))
print('t_total='+str(round(t4-t1,3)))
o3d.visualization.draw_geometries(geometries)
            