import pyzed.sl as sl
import scipy.io as scio

init = sl.InitParameters()
init.depth_mode = sl.DEPTH_MODE.NEURAL_PLUS
init.coordinate_units = sl.UNIT.METER
init.camera_fps = 30
init.camera_resolution = sl.RESOLUTION.HD1080
init.coordinate_system=sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP

res = sl.Resolution()
res.width = 1920
res.height = 1080

class ZED_Cam():
    def __init__(self, _init = init, _res = res):
        self.camera = sl.Camera()
        self.paras = _init
        self.resolution = _res

        self.status = False
        self.data_flag = False
        
        self.posture = sl.SensorsData()
        self.quaternion = []
        self.left_img = sl.Mat()
        self.depth_img = sl.Mat()
        self.point_cloud = sl.Mat() # (_res.width, _res.height, sl.MAT_TYPE.F32_C4, sl.MEM.CPU)

    def openCam(self):
        status = self.camera.open(self.paras)
        print(repr(status))
        if status != sl.ERROR_CODE.SUCCESS:
            self.status = False
        else:
            self.status = True

    def closeCam(self):
        self.camera.close()
    
    def getData(self):
        if self.status == False:
            print('------------- Error. Please open ZED camera first!')
            return
        if self.camera.grab() == sl.ERROR_CODE.SUCCESS:
            if self.camera.get_sensors_data(self.posture, sl.TIME_REFERENCE.CURRENT) == sl.ERROR_CODE.SUCCESS:
                self.quaternion = self.posture.get_imu_data().get_pose().get_orientation().get()
            else:
                self.quaternion = []
            self.camera.retrieve_image(self.left_img, view=sl.VIEW.LEFT)
            self.camera.retrieve_measure(self.depth_img, sl.MEASURE.DEPTH)
            self.camera.retrieve_measure(self.point_cloud, sl.MEASURE.XYZRGBA, sl.MEM.CPU) # ,res
            self.data_flag = True
        else:
            self.data_flag = False

    def saveData(self, root, fn):
        if self.status == False:
            print('------------- Error. Please open ZED camera first!')
            return
        if self.data_flag == False:
            print('------------- Error. No new data in memory!')
            return
        err1 = self.left_img.write(root + fn + '.png')
        err2 = self.point_cloud.write(root + fn + '.ply')
        point = self.point_cloud.get_data()
        scio.savemat(root + fn + '.mat', {'img_3D':point})
        ZED_posture = (" \t Orientation: [ Ox: {0}, Oy: {1}, Oz {2}, Ow: {3} ]"
                .format(self.quaternion[0], self.quaternion[1], self.quaternion[2], self.quaternion[3]))
        with open(root + fn + '.txt', 'w', encoding='utf-8') as file:
            file.write(ZED_posture)
        self.data_flag = False
        print('------------- Data saved!')