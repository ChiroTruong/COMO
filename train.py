from ultralytics import YOLO
import torch
torch.use_deterministic_algorithms(False)
import warnings
warnings.filterwarnings("ignore", message=".*does not have a deterministic implementation.*")
import os
os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"

CKPT = "./last.pt"
TOTAL_EPOCHS = 150
YAML = "./ultralytics/cfg/models/COMO/yolov8_como.yaml"
DATA = "./ultralytics/cfg/datasets/DroneVehicle.yaml"

if __name__ == "__main__":
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch", -1)
    has_optimizer = ckpt.get("optimizer") is not None
    print(f"epoch={epoch} | optimizer={'có' if has_optimizer else 'None'}")
    print("train_args:", ckpt.get("train_args"))

    if has_optimizer and epoch >= 0:
        # Checkpoint đầy đủ -> resume thật
        # Đưa file vào đúng thư mục weights của run cũ nếu cần:
        # ./run/train/yolov8s-como-Drone/weights/last.pt
        model = YOLO(CKPT)
        model.train(resume=True)   # mọi tham số lấy từ train_args trong checkpoint
    else:
        # Checkpoint đã strip -> chỉ nạp trọng số, train tiếp với optimizer mới
        done_epochs = 49  # <-- điền số epoch bạn đã train được trước đó
        model = YOLO(YAML)
        model.load(CKPT)
        model.train(
            data=DATA,
            epochs=TOTAL_EPOCHS - done_epochs,
            imgsz=640,
            batch=64,
            device="0,1",
            lr0=0.002,
            warmup_epochs=1,
            name="yolov8s-como-Drone-ft",
        )
