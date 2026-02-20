if __name__ == "__main__":
    from ultralytics import YOLO
    model = YOLO('yolo11n.pt')
    model.train(data='datasets/data.yaml', epochs=30, imgsz=640,  batch=2, workers=4, cache=True, amp=True)


