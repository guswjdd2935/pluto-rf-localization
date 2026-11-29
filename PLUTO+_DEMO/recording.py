"""Stream the audience view to a Motion JPEG AVI at its original resolution."""
import io
import struct
import time
from datetime import datetime
from pathlib import Path


def chunk(tag, data):
    return tag + struct.pack("<I", len(data)) + data + b"\0" * (len(data) % 2)


class Recording:
    fps = 8

    def __init__(self, directory, frame):
        directory = Path(directory)
        directory.mkdir(exist_ok=True)
        self.path = directory / datetime.now().strftime("PLUTO_%Y%m%d_%H%M%S_%f.avi")
        self.partial = self.path.with_suffix(".avi.partial")
        self.file = self.partial.open("xb")
        self.size = frame.size
        self.index = []
        self.largest = 0
        self.start_time = time.monotonic()
        try:
            self.file.write(self.header(0, 0))
            self.movi = self.file.tell() - 4
            self.append(frame)
        except BaseException:
            self.file.close()
            raise

    def header(self, file_size, movi_size):
        width, height = self.size
        n = len(self.index)
        main = struct.pack("<14I", 1000000 // self.fps, self.largest*self.fps, 0, 16,
                           n, 0, 1, self.largest, width, height, 0, 0, 0, 0)
        stream = struct.pack("<4s4sIHH8I4h", b"vids", b"MJPG", 0, 0, 0,
                             0, 1, self.fps, 0, n, self.largest, 0xffffffff, 0, 0, 0, width, height)
        bitmap = struct.pack("<IiiHH4sIiiII", 40, width, height, 1, 24, b"MJPG",
                             width*height*3, 0, 0, 0, 0)
        headers = chunk(b"LIST", b"hdrl" + chunk(b"avih", main) +
                        chunk(b"LIST", b"strl" + chunk(b"strh", stream) + chunk(b"strf", bitmap)))
        return b"RIFF" + struct.pack("<I", file_size) + b"AVI " + headers + b"LIST" + struct.pack("<I", movi_size) + b"movi"

    def append(self, frame):
        due = int((time.monotonic() - self.start_time) * self.fps) + 1
        if len(self.index) >= due:
            return
        buf = io.BytesIO()
        frame.save(buf, format="JPEG", quality=86, subsampling=0)
        data = buf.getvalue()
        self.largest = max(self.largest, len(data))
        packet = chunk(b"00dc", data)
        while len(self.index) < due:
            if self.file.tell() + len(packet) + 16*(len(self.index)+1) >= 2**31:
                raise OverflowError("영상 한 파일의 크기 한도에 도달했습니다.")
            self.index.append(struct.pack("<4sIII", b"00dc", 16, self.file.tell()-self.movi, len(data)))
            self.file.write(packet)

    def finish(self):
        try:
            end = self.file.tell()
            self.file.write(chunk(b"idx1", b"".join(self.index)))
            header = self.header(self.file.tell()-8, end-self.movi)
            self.file.seek(0)
            self.file.write(header)
        finally:
            self.file.close()
        self.partial.replace(self.path)
        return self.path
