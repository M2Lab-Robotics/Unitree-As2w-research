import math
import struct

# 用于映射远程遥控器上的按键
class KeyMap:
    R1 = 0
    L1 = 1
    start = 2
    select = 3
    R2 = 4
    L2 = 5
    F1 = 6
    F2 = 7
    A = 8
    B = 9
    X = 10
    Y = 11
    up = 12
    right = 13
    down = 14
    left = 15

# 解析远程遥控器的输入数据
class RemoteController:
    def __init__(self):
        self.lx = 0
        self.ly = 0
        self.rx = 0
        self.ry = 0 # 左摇杆和右摇杆的x和y轴位置
        self.button = [0] * 16 # 存储每个按键的状态，0为未按下，1为按下

    def set(self, data):
        data = bytes(data)
        # wireless_remote
        keys = struct.unpack("<H", data[2:4])[0]
        for i in range(16):
            self.button[i] = (keys & (1 << i)) >> i
        self.lx = struct.unpack("<f", data[4:8])[0]
        self.rx = struct.unpack("<f", data[8:12])[0]
        self.ry = struct.unpack("<f", data[12:16])[0]
        self.ly = struct.unpack("<f", data[20:24])[0]


def velocity_to_sticks(command, limits=(1.0, 0.5, math.pi / 4)):
    """Inverse of deploy.common.runtime.remote_velocity_command -> (lx, ly, rx, ry)."""
    vx, vy, wz = (float(command[0]), float(command[1]), float(command[2]))
    ly = max(-1.0, min(1.0, vx / limits[0]))
    lx = max(-1.0, min(1.0, -vy / limits[1]))
    rx = max(-1.0, min(1.0, -wz / limits[2]))
    return lx, ly, rx, 0.0


def pack_wireless_remote(buttons=(), lx=0.0, ly=0.0, rx=0.0, ry=0.0):
    """Pack virtual remote state into the 40-byte Unitree wireless_remote payload."""
    buf = bytearray(40)
    keys = 0
    for key_idx in buttons:
        idx = int(key_idx)
        if not 0 <= idx < 16:
            raise ValueError(f"Invalid remote button index: {key_idx}")
        keys |= 1 << idx
    struct.pack_into("<H", buf, 2, keys)
    struct.pack_into("<f", buf, 4, float(lx))
    struct.pack_into("<f", buf, 8, float(rx))
    struct.pack_into("<f", buf, 12, float(ry))
    struct.pack_into("<f", buf, 20, float(ly))
    return list(buf)
