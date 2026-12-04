"""识别线程：读取视频并运行检测，只发布最新结果，界面线程不被推理阻塞。"""
from dataclasses import dataclass
import threading


@dataclass(frozen=True)
class VisionResult:
    sequence: int
    generation: int
    received_at: float
    frame: object
    detections: list


class VisionWorker:
    """camera 需提供 read/received_at/generation/release；detect 为空时只传画面。"""
    def __init__(self, camera, detect=None):
        self.camera = camera
        self.detect = detect
        self.error = ""
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self._latest = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        sequence = 0
        generation = None
        try:
            while not self.stop.is_set():
                ok, frame = self.camera.read()
                if not ok:
                    self.stop.wait(0.01)
                    continue
                received_at, current = self.camera.received_at, self.camera.generation
                detections = self.detect(frame, current != generation) if self.detect else []
                generation = current
                sequence += 1
                with self.lock:
                    self._latest = VisionResult(sequence, current, received_at, frame, detections)
        except Exception as exc:  # 线程退出后画面会过期，界面随即停止运动。
            self.error = f"{type(exc).__name__}: {exc}"

    def latest(self):
        with self.lock:
            return self._latest

    def close(self):
        self.stop.set()
        self.thread.join(timeout=6)
        self.camera.release()


def yolo_detector(model_path, device="0", imgsz=960, conf=0.1):
    """加载 YOLO + ByteTrack。在主线程调用，便于启动时直接报错。"""
    import torch
    from ultralytics import YOLO

    from .desktop import tracked_detections

    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("当前环境无法使用 NVIDIA 显卡，可加 --device cpu 或 --no-vision")
    model = YOLO(str(model_path))

    def detect(frame, new_stream):
        if new_stream:  # 重新连接后的临时编号没有身份连续性。
            for tracker in getattr(getattr(model, "predictor", None), "trackers", []):
                tracker.reset()
        result = model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=imgsz,
                             conf=conf, device=device, verbose=False)[0]
        return tracked_detections(result)

    return detect
