# firmware/camera.py -- OpenMV Cam H7 Plus 摄像头统一封装
# H7 Plus 官方文档(v5.0.0)用 csi 模块驱动 OV5640（5MP 卷帘快门，可拆卸载板）；
# 旧固件用经典 sensor 模块。运行时探测可用模块，返回统一接口 camera 对象。
# 统一接口：init_camera() -> cam（snapshot() -> image，img.width()/height() 可用）。
try:
    import csi
    _HAS_CSI = True
except ImportError:
    _HAS_CSI = False


def init_camera(qvga=True, rgb565=True):
    # 初始化摄像头并返回 camera 对象。qvga=True -> 320x240（cx_offset 以 160 为中心）；
    # rgb565=True -> 彩色。csi 优先，sensor 回退。
    if _HAS_CSI:
        cam = csi.CSI()
        cam.reset()
        cam.pixformat(csi.RGB565 if rgb565 else csi.GRAYSCALE)
        cam.framesize(csi.QVGA if qvga else csi.VGA)
        cam.snapshot(time=2000)   # 等自动曝光/白平衡稳定
        # OV5640 自动对焦（5.0.0 csi ioctl），否则画面发虚
        try:
            cam.ioctl(csi.IOCTL_TRIGGER_AUTO_FOCUS)
            import time as _t
            _t.sleep_ms(600)
            cam.ioctl(csi.IOCTL_WAIT_ON_AUTO_FOCUS)
        except Exception:
            pass
        return cam
    import sensor
    sensor.reset()
    sensor.set_pixformat(sensor.RGB565 if rgb565 else sensor.GRAYSCALE)
    sensor.set_framesize(sensor.QVGA if qvga else sensor.VGA)
    sensor.skip_frames(200)
    return sensor


def snapshot(cam):
    # 采集一帧图像（统一封装，适配 csi/sensor 两种接口）
    return cam.snapshot()
