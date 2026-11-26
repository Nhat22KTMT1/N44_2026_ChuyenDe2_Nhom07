# Seam carving: greedy so với tối ưu (min-cost flow)

Đồ án phân tích thuật toán. Câu hỏi nghiên cứu: xóa k seam tuần tự (greedy) kém tối ưu bao nhiêu
so với chọn k seam rời nhau tối ưu cùng lúc, và cái giá về thời gian là bao nhiêu?

## Cài đặt và chạy
```
pip install -r requirements.txt
python check_conjecture.py # kiểm tra giả thuyết mục 2.7 (3000 ma trận): G2 có bao giờ tốt hơn tối ưu không
python verify.py          # kiểm tra đúng (DP = Dijkstra = vét cạn; flow = vét cạn) + tìm phản ví dụ
python demo.py            # thu hẹp 1 ảnh bằng 6 phương pháp -> results/demo_objects.png
python demo.py anh.jpg 25 # dùng ảnh của bạn, thu hẹp 25% chiều rộng
python bench.py --quick   # thí nghiệm nhanh (~1 giây); bỏ --quick để chạy đầy đủ (~vài giây đến vài phút)
python plots.py           # vẽ biểu đồ từ results/*.csv
```
Muốn dùng ảnh thật cho thí nghiệm B: bỏ file .jpg/.png vào thư mục `images/` (khuyến nghị 15-20 ảnh:
phong cảnh, người, kiến trúc nhiều đường thẳng). Nếu thư mục trống, chương trình dùng 5 ảnh tổng hợp.

## Cấu trúc
| File | Vai trò | Chương báo cáo |
|---|---|---|
| `seam/energy.py` | Sobel (backward), chi phí forward energy | Ch.2 |
| `seam/seam_dp.py` | DP 1 seam (NumPy, Python thuần, forward) | Ch.3 |
| `seam/seam_dijkstra.py` | Dijkstra trên lưới, để so với DP | Ch.3 |
| `seam/seam_flow.py` | Min-cost flow cho k seam tối ưu (SSP + potential) | Ch.3 |
| `seam/carve.py` | Xóa seam; `greedy_disjoint`, `greedy_compact`, `carve_image` | Ch.2-3 |
| `seam/bruteforce.py` | Vét cạn trên ma trận nhỏ | Ch.3 (kiểm tra đúng) |
| `verify.py` | Kiểm thử + phản ví dụ | Ch.3 |
| `bench.py`, `plots.py` | Thí nghiệm A, B và biểu đồ | Ch.5 |
| `demo.py` | Ảnh minh họa (thí nghiệm C, phần thị giác) | Ch.5 |

## Hai loại "greedy" (điểm tinh tế quan trọng, nhớ viết vào Ch.2)
- **greedy_disjoint**: lặp DP trên ảnh gốc, pixel đã chọn bị cấm. Cùng tập nghiệm khả thi với min-cost flow
  nên gap >= 0 luôn đúng. Đây là phép so sánh "thuần thuật toán". Nó có thể bị kẹt (không đủ k seam)
  dù flow vẫn tìm được; code ghi nhận bằng cột `disjoint_stuck`.
- **greedy_compact**: seam carving chuẩn (xóa seam, dồn cột, tìm tiếp). Tập khả thi về lý thuyết rộng hơn.
  **Quan sát thực nghiệm:** trên 3000 ma trận ngẫu nhiên và 800 trường hợp có vét cạn, `greedy_compact`
  chưa bao giờ tốt hơn flow. Mình chưa chứng minh được đây là định lý (giả thuyết: tập pixel bị xóa của
  greedy_compact luôn tách được thành k seam rời nhau trên ảnh gốc bằng cách ghép lại theo thứ tự).
  Nếu bạn chứng minh được, đó là một bổ đề đẹp cho Ch.3; nếu không, ghi rõ là quan sát thực nghiệm.

## Kết quả mẫu (ảnh tổng hợp, chạy trên máy của mình; số của bạn sẽ khác)
- DP, Dijkstra, vét cạn cho cùng chi phí 1 seam; min-cost flow khớp vét cạn với k = 2, 3.
- Độ dốc log-log: DP Python thuần ≈ 1.0 (O(WH)), Dijkstra ≈ 1.07 (O(WH log WH)). Bản NumPy dốc thấp hơn
  (~0.6) vì chi phí cố định mỗi hàng chi phối ở kích thước nhỏ: nên giải thích trong báo cáo.
- Phản ví dụ greedy_disjoint nhỏ nhất tìm được: ma trận 3x4, k = 3, tối ưu = 46, greedy = 47 (xem `verify.py`).
- greedy_compact chỉ kém tối ưu ~0.26% về năng lượng (trung bình, lớn nhất ~1.3%), trong khi flow chậm hơn greedy ~18 lần.
  Kết luận hợp lý: với năng lượng cố định, greedy chuẩn gần như tối ưu và rất rẻ.
  Hãy kiểm tra lại trên ảnh thật trước khi kết luận trong báo cáo.

## Hạn chế cần nói thẳng trong báo cáo
- Min-cost flow viết bằng Python thuần nên chỉ chạy được ảnh cỡ vài trăm pixel mỗi chiều. Muốn nhanh hơn
  thì thay bằng `ortools` (SimpleMinCostFlow, lõi C++) hoặc cài lại bằng C++.
- So sánh flow/greedy phụ thuộc cách cài đặt (Python vs NumPy); nêu rõ khi báo cáo tỉ lệ thời gian.
- So sánh dùng năng lượng cố định. Seam carving thật tính lại năng lượng sau mỗi lần xóa
  (`carve_image(..., 'backward')`), nên kết luận về gap không tự động áp dụng cho bản đó.
- Chưa có khảo sát người dùng và chưa có phần neuron / RL (mở rộng, làm nếu còn thời gian).

## Chạy theo kiểu bài thầy cho (đọc stdin, in stdout)
**Đầu vào**
```
H W k              # H hàng, W cột, k seam cần xóa
H dòng, mỗi dòng W số   # năng lượng e(i,j) của từng pixel
```
**Đầu ra**
```
T                  # tổng năng lượng nhỏ nhất của k seam đôi một không chung pixel (hoặc "NO" nếu không có k seam)
k dòng, mỗi dòng H số   # cột (đánh số từ 1) của từng seam ở hàng 1..H
```
Ví dụ `tests/01.in` -> `tests/01.out`:
```
5 5 1                 10
9 4 7 3 8             4 3 2 2 3
2 8 1 6 5
7 3 9 2 4
6 1 5 8 3
4 9 2 7 6
```
(Kiểm tra tay: 3 + 1 + 3 + 1 + 2 = 10.)

```
python solve.py < tests/01.in                  # thuật toán tối ưu (min-cost flow)
python solve.py --algo greedy < tests/02.in    # seam carving chuẩn
python solve.py --algo disjoint < tests/03.in  # greedy trên ảnh gốc (sai ở test 03: 47 thay vì 46)
python run_tests.py                            # chấm mọi test trong tests/
python run_tests.py --algo disjoint            # xem greedy sai ở test nào
python run_tests.py --random 200               # 200 test ngẫu nhiên đối chiếu vét cạn
python make_input.py anh.jpg 80 10 > anh.in    # biến ảnh thật thành input rồi: python solve.py < anh.in
```
Bộ chấm không so khớp từng ký tự vì đáp án không duy nhất (nhiều bộ seam cùng tổng). Nó so T với file `.out`
rồi kiểm tra các seam in ra có hợp lệ (liên thông, không chung pixel) và cộng đúng bằng T.
Lưu ý: `.out` của test 05, 06 do chính `solve.py` tạo ra (đã đối chiếu vét cạn với test 01 đến 03 và 05;
test 06 quá lớn để vét cạn), nên khi báo cáo hãy nói rõ test nào có đáp án đối chứng độc lập.
