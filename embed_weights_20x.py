"""
将 weights_20x_packed.bin 追加到 pbrain 可执行文件末尾，形成单文件可执行程序。

尾部格式： [blob][uint64 little-endian blob_size][8 字节魔数 "KG20WTP1"]
运行时由 pbrain_freestyle20x.c 从自身 exe 尾部读取。
"""
import os
import struct
import sys

MAGIC = b"KG20WTP1"


def embed(exe_path, blob_path):
    with open(blob_path, "rb") as f:
        blob = f.read()
    if len(blob) == 0 or len(blob) % 4 != 0:
        raise ValueError("invalid packed weight blob")

    with open(exe_path, "r+b") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        if size >= 16:
            f.seek(size - 16)
            footer = f.read(16)
            if footer[8:16] == MAGIC:
                old_size = struct.unpack("<Q", footer[:8])[0]
                if old_size + 16 <= size:
                    # 去掉旧的嵌入权重，避免重复追加
                    f.truncate(size - 16 - old_size)
        f.seek(0, os.SEEK_END)
        f.write(blob)
        f.write(struct.pack("<Q", len(blob)))
        f.write(MAGIC)

    print(f"Embedded {len(blob)} bytes of weights into {exe_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python embed_weights_20x.py <exe> <weights_20x_packed.bin>")
        sys.exit(1)
    embed(sys.argv[1], sys.argv[2])
