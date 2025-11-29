import os
import numpy as np
from skimage import draw
from skimage import io
from skimage import morphology
from scipy.spatial import ConvexHull, distance
import itertools

def xy2mask(img_path, label_path):
    img = io.imread(img_path)
    R = img[:,:,0]
    G = img[:,:,1]
    B = img[:,:,2]
    mask1 = (G>R+10)*(G>B+10)
    mask2 = (2.*G-1.1*(R+B))>0
    mask_exg = mask1 * mask2
    # mask_exg = morphology.opening(mask_exg,morphology.disk(3))
    mask_exg = morphology.opening(mask_exg,morphology.disk(5))
    mask_exg = morphology.erosion(mask_exg,morphology.disk(3))

    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            ii = 0
            for line in f.readlines():
                ii = ii + 1
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                coords = list(map(float, parts[1:]))
                points = np.array(coords).reshape(-1, 2)
                points[:, 0] *= w
                points[:, 1] *= h
                points = points.astype(np.int32)
                rr, cc = draw.polygon(points[:, 1], points[:, 0], shape=(h, w))
                mask[rr, cc] = ii
    mask_final = mask*mask_exg
    return mask_final

def ExG_seg(img):
    R = img[:,:,0]
    G = img[:,:,1]
    B = img[:,:,2]
    mask1 = (G>R+10)*(G>B+10)
    mask2 = (2.*G-1.1*(R+B))>0
    mask_exg = mask1 * mask2
    mask_exg = morphology.opening(mask_exg,morphology.disk(5))
    mask_exg = morphology.erosion(mask_exg,morphology.disk(3))
    return mask_exg
    
def io_2Dseg3DRGB(D_mat, mask, label):
    pp = np.argwhere(mask > 0)
    list_len = len(pp)
    xyz_list = np.zeros((list_len, 3))
    ann_list = np.zeros((list_len, 1))
    for ii in range(0,list_len):
        xyz_list[ii, :] = [D_mat[pp[ii,0], pp[ii,1], 0], D_mat[pp[ii,0], pp[ii,1], 1], D_mat[pp[ii,0], pp[ii,1], 2]]
        ann_list[ii, :] = label
    return xyz_list, ann_list

def io_2Dseg3Dmat(D_mat, mask):
    # xyz_mat = D_mat
    # xyz_mat[:,:,0] = D_mat[:,:,0]*mask
    # xyz_mat[:,:,1] = D_mat[:,:,1]*mask
    # xyz_mat[:,:,2] = D_mat[:,:,3]*mask
    stacked_mask = np.stack((mask, mask, mask), axis=2)
    xyz_mat = D_mat[:,:,0:3]*stacked_mask
    return xyz_mat

def io_2DboxSeg3D(D_mat, box):
    xyz_mat = D_mat[int(box[1])-1:int(box[3]),int(box[0])-1:int(box[2]),0:3]
    return xyz_mat

def keyPoints_crownWidth(points):
    hull = ConvexHull(points)
    vertices = points[hull.vertices]  # 获取凸包上的顶点
    farthest_pair = None
    max_distance = 0
    for p1, p2 in itertools.combinations(vertices, 2):
        dist = distance.euclidean(p1, p2)
        if dist > max_distance:
            max_distance = dist
            o1 = p1
            o2 = p2
    return o1, o2, max_distance