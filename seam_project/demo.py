"""Thu hẹp 1 ảnh bằng nhiều phương pháp rồi lưu ảnh so sánh.
Chạy: python demo.py [đường_dẫn_ảnh] [phần_trăm_thu_hẹp]
Không truyền ảnh thì dùng ảnh tổng hợp 'objects'."""
import sys
import numpy as np
from PIL import Image
from seam.images import synthetic_images
from seam.carve import carve_image


def save_labeled(results, H, W, pct, k):
    """Ảnh có nhãn (a)...(g), 2 hàng x 4 cột; đường nét đứt là khung ảnh gốc để thấy rõ phần bị thu hẹp."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    names = ["(a) Ảnh gốc", "(b) Co đều", "(c) Cắt giữa", "(d) Backward\n(tính lại năng lượng)",
             "(e) Forward energy", "(f) Năng lượng cố định\n(xóa tuần tự)", "(g) Min-cost flow\n(tối ưu)"]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (key, im), name in zip(axes.ravel(), results.items(), names):
        h, w = im.shape[:2]
        ax.imshow(np.clip(im, 0, 255).astype(np.uint8), extent=(0, w, h, 0), interpolation="nearest")
        ax.add_patch(Rectangle((0, 0), W, H, fill=False, ls="--", ec="#888", lw=0.8))
        ax.set_xlim(-2, W + 2); ax.set_ylim(H + 2, -2)
        ax.set_title(f"{name}\n{w}×{h}", fontsize=10)
    fig.suptitle(f"Thu hẹp {pct:g}% chiều rộng (xóa k = {k} cột)", fontsize=11)
    fig.tight_layout()
    import os
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/hinh_1_1_demo_co_nhan.png", dpi=200)
    plt.close(fig)
    print("Đã lưu figures/hinh_1_1_demo_co_nhan.png")


def main():
    if len(sys.argv) > 1:
        im = Image.open(sys.argv[1]).convert("RGB")
        im = im.resize((200, max(1, round(im.size[1] * 200 / im.size[0]))))
        img = np.asarray(im, dtype=np.float64)
        name = "demo_custom"
    else:
        img = synthetic_images(90, 140)["objects"]
        name = "demo_objects"
    pct = float(sys.argv[2]) if len(sys.argv) > 2 else 25
    H, W = img.shape[:2]
    k = int(W * pct / 100)
    results = {"original": img}
    # baseline: co đều và cắt giữa
    nw = W - k
    xs = np.linspace(0, W - 1, nw).round().astype(int)
    results["co_deu"] = img[:, xs]
    s = k // 2
    results["cat_giua"] = img[:, s:s + nw]
    for m in ("backward", "forward", "fixed", "flow"):
        results[m] = carve_image(img, k, m)
    canvas = np.full((H, (W + 6) * len(results)), 255.0 if img.ndim == 2 else 255.0)
    canvas = np.full((H, (W + 6) * len(results), 3), 255.0)
    x = 0
    for lab, r in results.items():
        canvas[:, x:x + r.shape[1]] = r
        print(f"{lab:10s} -> {r.shape[1]}x{r.shape[0]}")
        x += W + 6
    out = f"results/{name}.png"
    Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).resize(
        (canvas.shape[1] * 3, canvas.shape[0] * 3), Image.NEAREST).save(out)
    print("Đã lưu", out, "(thứ tự:", ", ".join(results), ")")
    save_labeled(results, H, W, pct, k)


if __name__ == "__main__":
    main()
