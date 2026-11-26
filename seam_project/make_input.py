"""Chuyển 1 ảnh thật thành file input cho solve.py.
   python make_input.py anh.jpg 80 10 > anh.in      (rộng 80 pixel, xóa k=10 seam)
   python solve.py < anh.in"""
import sys
import numpy as np
from PIL import Image
from seam.energy import sobel_energy

path, width, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
im = Image.open(path).convert("RGB")
im = im.resize((width, max(1, round(im.size[1] * width / im.size[0]))))
e = np.rint(sobel_energy(np.asarray(im, dtype=np.float64))).astype(int)
print(e.shape[0], e.shape[1], k)
for row in e:
    print(*row)
