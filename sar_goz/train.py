"""YOLO eğitimi — denizde küçük nesneler için ayarlanmış.

Drone görüntüleri büyük (ör. 3840x2160), yüzücüler çok küçük. Bu yüzden:
- yüksek giriş çözünürlüğü (imgsz 1280),
- renk/parlaklık artırımı (güneş yansıması, farklı deniz renkleri),
- dikey çevirme açık (kuşbakışı görüntüde yön anlamsız).
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs",
        name="sar",
        exist_ok=True,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.02,
        hsv_s=0.6,
        hsv_v=0.5,
        mosaic=1.0,
        close_mosaic=10,
        patience=15,
    )
    metrics = model.val(data=args.data, imgsz=args.imgsz)
    print("mAP50:", metrics.box.map50, "mAP50-95:", metrics.box.map)
    for row, class_id in enumerate(metrics.box.ap_class_index):
        name = model.names[int(class_id)]
        print(f"  {name:28s} mAP50={metrics.box.ap50[row]:.3f}")


if __name__ == "__main__":
    main()
