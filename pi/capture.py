"""Raspberry Pi kamera çekim aracı (Pi seti, B deneyi).

Her çalıştırmada TEK bir koşul (ışık + arka plan) sabittir; o koşulda bütün meyveler sırayla çekilir.
Sonra koşul değiştirilip araç yeniden çalıştırılır (3 ışık x 2 arka plan = 6 oturum).

Işık kodları  : L1 = pencere ışığı, L2 = laboratuvar floresanı, L3 = loş sıcak LED
Arka plan     : B1 = düz beyaz, B2 = karışık
Meyve kimliği : AP01 (elma), BN01 (muz), OR01 (portakal), PR01 (armut)

Kullanım (Pi üzerinde):
    python pi/capture.py --lighting L1 --background B1 --capturer yaman
    # Pi dışında boru hattını denemek için (kamera olmadan):
    python pi/capture.py --lighting L1 --background B1 --backend fake --auto-ids AP01 BN01 PR01
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import fruit_from_id  # noqa: E402

LIGHTS = {"L1": "pencere", "L2": "floresan", "L3": "loş LED"}
BACKGROUNDS = {"B1": "düz beyaz", "B2": "karışık"}
FIELDS = ["relpath", "fruit_id", "fruit", "lighting", "background", "angle",
          "capturer", "timestamp", "width", "height", "backend"]


class Camera:
    def __init__(self, backend: str, size: tuple[int, int]):
        self.size = size
        if backend == "auto":
            backend = "picamera2"
            try:
                import picamera2  # noqa: F401
            except ImportError:
                backend = "opencv"
        self.backend = backend
        if backend == "picamera2":
            from picamera2 import Picamera2
            self.cam = Picamera2()
            self.cam.configure(self.cam.create_still_configuration(main={"size": size}))
            self.cam.start()
            time.sleep(2.0)  # otomatik pozlama ve beyaz dengesi otursun
        elif backend == "opencv":
            import cv2
            self.cv2 = cv2
            self.cam = cv2.VideoCapture(0)
            self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            if not self.cam.isOpened():
                raise SystemExit("Kamera açılamadı.")
        elif backend != "fake":
            raise SystemExit(f"Bilinmeyen arka uç: {backend}")

    def capture(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "picamera2":
            self.cam.capture_file(str(path))  # JPEG, renk sırası doğru
        elif self.backend == "opencv":
            for _ in range(3):  # tampondaki eski kareleri at
                self.cam.read()
            ok, frame = self.cam.read()
            if not ok:
                raise RuntimeError("Kare alınamadı")
            self.cv2.imwrite(str(path), frame)
        else:
            import numpy as np
            from PIL import Image
            rng = np.random.default_rng(abs(hash(path.name)) % 2**32)
            Image.fromarray(rng.integers(0, 255, (self.size[1], self.size[0], 3), dtype=np.uint8)).save(path)

    def close(self) -> None:
        if self.backend == "picamera2":
            self.cam.stop()
        elif self.backend == "opencv":
            self.cam.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lighting", required=True, choices=sorted(LIGHTS))
    ap.add_argument("--background", required=True, choices=sorted(BACKGROUNDS))
    ap.add_argument("--capturer", default="yaman")
    ap.add_argument("--out", default="data/pi_raw")
    ap.add_argument("--angles", type=int, default=4)
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 960], metavar=("W", "H"))
    ap.add_argument("--backend", default="auto", choices=["auto", "picamera2", "opencv", "fake"])
    ap.add_argument("--auto-ids", nargs="*", default=None, help="Etkileşimsiz deneme için meyve kimlikleri")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "capture_log.csv"
    new_log = not log_path.exists()
    cam = Camera(args.backend, tuple(args.size))
    print(f"Kamera: {cam.backend}  Koşul: {args.lighting} ({LIGHTS[args.lighting]}) + "
          f"{args.background} ({BACKGROUNDS[args.background]})")

    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_log:
            writer.writeheader()
        ids = iter(args.auto_ids) if args.auto_ids is not None else None
        n_total = 0
        while True:
            fid = next(ids, "") if ids else input("\nMeyve kimliği (ör. AP01; bitirmek için boş Enter): ").strip().upper()
            if not fid:
                break
            try:
                fruit = fruit_from_id(fid)
            except ValueError as e:
                print(e)
                continue
            angle = 1
            while angle <= args.angles:
                if ids is None:
                    cmd = input(f"  {fid} açı {angle}/{args.angles}: meyveyi yerleştir, Enter = çek, "
                                f"r = önceki açıyı tekrar çek, q = bu meyveyi bırak: ").strip().lower()
                    if cmd == "q":
                        break
                    if cmd == "r" and angle > 1:
                        angle -= 1
                ts = datetime.now().strftime("%Y%m%d-%H%M%S")
                rel = Path("images") / fid / f"{fid}_{args.lighting}_{args.background}_a{angle}_{ts}.jpg"
                cam.capture(out / rel)
                writer.writerow({"relpath": rel.as_posix(), "fruit_id": fid, "fruit": fruit,
                                 "lighting": args.lighting, "background": args.background, "angle": angle,
                                 "capturer": args.capturer, "timestamp": ts,
                                 "width": args.size[0], "height": args.size[1], "backend": cam.backend})
                f.flush()
                n_total += 1
                print(f"    kaydedildi: {rel}")
                angle += 1
    cam.close()
    print(f"\nBu oturumda {n_total} görüntü. Kayıt: {log_path}")
    print("Not: 'r' ile tekrar çekilen açılarda pi_index.py her açının en son çekimini kullanır.")


if __name__ == "__main__":
    main()
