import json
import time
from pathlib import Path

import serial

BAUD = 115200
TICK_US = 0.5
FEATURES = ["rms", "p2p", "crest_x100", "zcr", "mad", "diff_rms"]
COLUMNS_V1 = ["window", "mean", "rms", "p2p", "crest_x100", "zcr", "mad", "diff_rms", "fan"]
MEAN_MIN = 200
MEAN_MAX = 320
NO_CLASS = 255

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODEL_JSON = RESULTS_DIR / "model.json"
MODEL_HEADERS = [
    ROOT / "firmware" / "acoustic_detector" / "model.h",
    ROOT / "wokwi" / "model.h",
]


class Board:
    def __init__(self, port):
        self.ser = serial.Serial(port, BAUD, timeout=2)
        self.columns = list(COLUMNS_V1)
        self.classes = []
        time.sleep(2.0)
        self.ser.reset_input_buffer()
        self._read_header()

    def _read_header(self):
        self.ser.write(b"?")
        t_end = time.time() + 3.0
        while time.time() < t_end:
            line = self._line()
            if line.startswith("# classes="):
                names = line.split("=", 1)[1].split(",")
                self.classes = [] if names == ["none"] else names
            elif line.startswith("window,"):
                self.columns = line.split(",")
                return

    def _line(self):
        return self.ser.readline().decode("ascii", errors="ignore").strip()

    def send(self, text):
        self.ser.write(text.encode("ascii"))

    def read_row(self):
        line = self._line()
        if not line or line.startswith(("#", "window")):
            return None
        parts = line.split(",")
        if len(parts) != len(self.columns) or not all(p.isdigit() for p in parts):
            return None
        return dict(zip(self.columns, map(int, parts)))

    def next_row(self, timeout=3.0):
        t_end = time.time() + timeout
        while time.time() < t_end:
            row = self.read_row()
            if row is not None:
                return row
        raise SystemExit("No data from the board. Check the port and the firmware.")

    def set_fan(self, on, speed=None):
        if speed is not None:
            self.send(str(speed))
        if bool(self.next_row()["fan"]) != on:
            self.send("f")
        time.sleep(2.0)
        self.ser.reset_input_buffer()

    def class_name(self, pred):
        if 0 <= pred < len(self.classes):
            return self.classes[pred]
        return "none"

    def close(self):
        self.ser.close()


def mean_ok(row):
    return MEAN_MIN <= row["mean"] <= MEAN_MAX


def load_model(path=MODEL_JSON):
    if not Path(path).exists():
        return None
    return json.loads(Path(path).read_text())


def tree_predict(model, feats):
    node = 0
    while model["feature"][node] >= 0:
        if feats[model["feature"][node]] <= model["threshold"][node]:
            node = model["left"][node]
        else:
            node = model["right"][node]
    return model["value"][node]
