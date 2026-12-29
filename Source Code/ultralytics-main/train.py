from ultralytics import YOLO

# 网络配置路径

#model = YOLO(r'E:/Project/Project/structure/GhostConv.yaml')
#model = YOLO(r'E:/Project/Project/structure/ECA.yaml')
model = YOLO(r'/root/autodl-tmp/ACE/crack/YOLOv8_ACE/ultralytics-main/ACE.yaml')
model.info()
# 训练的一些参数，其他参数按需添加
results = model.train(data=r'/root/autodl-tmp/ACE/Crack.yaml',
                      epochs=200,
                      imgsz=640,
                      workers=0,
                      batch=16,
                      device=0,
                      cache=False,
                      )
