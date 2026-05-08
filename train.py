from ultralytics import YOLO

def main():

    model = YOLO("yolov8s.pt")

    model.train(
        data="dataset_kendaraan/data.yaml",

        epochs=180,
        imgsz=800,
        batch=8,
        device="cpu",
        workers=2,

        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.0005,

        patience=40,

# augmentasi
        degrees=2,
        translate=0.08,
        scale=0.25,
        shear=1.0,
        perspective=0.0003,


        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,

        mosaic=0.7,
        mixup=0.05,

        flipud=0.0,
        fliplr=0.5,

        amp=False,
        cache=False,

        project="runs",
        name="parkir_high_accuracy"
    )

if __name__ == "__main__":
    main()
