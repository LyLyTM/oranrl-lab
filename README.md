# oranrl-lab

Census chính xác (exact `Fraction`, thư viện chuẩn thuần) về điều phối
chung radio/fronthaul/cloud tiết kiệm năng lượng trong mạng O-RAN
cell-free massive MIMO, lấy cảm hứng từ arXiv:2612.38847
*"Transformer-Based RL for Energy-Aware Joint Radio, Fronthaul and Cloud
Resource Orchestration in O-RAN Cell-Free Massive MIMO Networks"*
(Chen, Meer, Wang, Topal, Cavdar; nộp 23/12/2026).

> Chỉ đọc abstract. Abstract nói: cell-free massive MIMO trên O-RAN cho
> phép điều phối chung radio, fronthaul và cloud để tiết kiệm năng
> lượng đáng kể, nhưng bộ điều phối phải mở rộng được và quyết định
> trong vài trăm mili-giây. EACTRL (transformer-based RL) quản lý chung
> chuỗi RF, optical network unit và bộ xử lý radio/cloud; với mục tiêu
> hiệu suất phổ (SE) cho trước, nó học chính sách gán UE–O-RU và kích
> hoạt antenna tại mỗi O-RU. Embedding transformer giúp một mô hình duy
> nhất phục vụ nhiều cấu hình mạng (số O-RU, số UE, mục tiêu SE khác
> nhau). So với MLP-RL huấn luyện riêng từng cấu hình, EACTRL đạt công
> suất tương đương, tỉ lệ thỏa mãn SE giảm nhẹ ở tải cao, nhưng giảm
> 86,3% tổng thời gian huấn luyện cho 22 cấu hình; tiết kiệm công suất
> cao nhất trong các benchmark quyết định nhanh và tiệm cận benchmark
> tối ưu không mở rộng được ở tải thấp. Lab này **không** tái lập mô
> hình/số đo gốc.

## Mô hình tự hình thức hoá

- **Mạng đồ chơi**: 3 O-RU, mỗi O-RU kích hoạt 0–4 antenna, 4 UE với hệ
  số kênh hữu tỉ cố định (UE biên gần O-RU biên, một UE ở giữa).
- **Quyết định**: số antenna mỗi O-RU (5³) × mặt nạ gán UE–O-RU
  (7⁴, mỗi UE gán ít nhất một O-RU) = **300.125 cấu hình** đếm vét cạn.
- **SE proxy** của UE: tín hiệu từ các O-RU được gán chia cho
  4·(1 + nhiễu từ O-RU không được gán) — gán thêm O-RU vừa cộng tín
  hiệu vừa triệt nhiễu liên kết chéo.
- **Công suất**: cố định 4/O-RU bật + 1/antenna + fronthaul 2/O-RU có
  UE gán + cloud 1/2 mỗi UE. Mọi đại lượng là `Fraction` chính xác.

## Phát hiện chính

- **Tối ưu là tắt 2/3 mạng**: ở mục tiêu SE 1/16, 1/8, 1/4, cấu hình
  rẻ nhất đều chỉ bật O-RU giữa với 1, 2, 4 antenna (công suất 9, 10,
  12), tắt hẳn hai O-RU biên — chi phí cố định + fronthaul khiến gộp
  tải thắng phân tán ở tải thấp, đúng vùng abstract nói EACTRL tiệm
  cận tối ưu. So với all-on (công suất 32), đạt SE 1/4 chỉ tốn 12,
  tiết kiệm đúng 5/8 công suất.
- **Vách đá Pareto**: biên Pareto công suất–min-SE đi (9, 1/16) →
  (10, 1/8) → (11, 3/16) → (12, 1/4) rồi nhảy thẳng lên (19, 5/16):
  ngân sách 13–18 không mua thêm được chút SE nào vì bật O-RU thứ hai
  tốn cố định 4 + fronthaul 2 + antenna. Tới (32, 1) khi all-on/gán
  tất cả.
- **Leo đồi từ all-on kẹt xa tối ưu**: greedy giảm antenna/bỏ liên kết
  từng bước dừng ở công suất 12/19/21 cho mục tiêu 1/16, 1/8, 1/4 —
  gần gấp đôi tối ưu 9/10/12 — vì nó không bao giờ dám tắt hẳn một
  O-RU đang gánh liên kết. Đây là lý do chính sách học (RL) có đất
  diễn so với heuristic cục bộ.
- **Gán nearest tự gây nhiễu**: all-on nhưng mỗi UE chỉ gán O-RU gần
  nhất cho min-SE chỉ 1/6 ở cùng công suất 32, trong khi gán tất cả
  đạt min-SE 1 — trong mô hình này liên kết chéo không gán là nhiễu
  thuần, nên "cell-free" gán rộng thắng "cellular" gán hẹp tuyệt đối.
- **Kha thi hiếm dần theo mục tiêu**: tỉ lệ cấu hình đạt SE mọi UE là
  60421/300125 ≈ 20,1% ở 1/16, 8844/300125 ≈ 2,95% ở 1/4 và
  716/300125 ≈ 0,24% ở 1/2 — không gian chính sách tốt rất hẹp, quyết
  định ngẫu nhiên gần như chắc chắn trượt mục tiêu.
- **Giá trị biên antenna giảm dần**: tăng đồng loạt mỗi O-RU từ 0→4
  antenna (gán nearest) cho min-SE tăng 1/12, 1/24, 1/40, 1/60 — mỗi
  antenna sau đáng giá bằng một nửa, rồi 3/5, rồi 2/3 antenna trước.
- **Công suất tối ưu dưới tuyến tính theo tải**: SE ≥ 1/4 tốn 15/2
  (1 UE), 11 (2 UE), 23/2 (3 UE), 12 (4 UE) — UE thứ tư gần như miễn
  phí vì hạ tầng cố định đã bật sẵn; đây là động lực kinh tế của việc
  một mô hình phục vụ nhiều cấu hình/tải.
- **Số học huấn luyện từ abstract**: giảm 86,3% cho 22 cấu hình nghĩa
  là mô hình chung tốn 1507/500 ≈ 3,01 đơn vị so với 22 đơn vị huấn
  luyện riêng (speedup 1000/137 ≈ 7,30 lần), tức mỗi cấu hình được
  phục vụ chỉ tốn 137/1000 chi phí một lần huấn luyện riêng.

## Chạy

```bash
python3 -m unittest discover -s tests   # 16 test
python3 -m benchmarks.bench             # các bảng census
```

## English summary

Exact-`Fraction` census of energy-aware joint radio/fronthaul/cloud
orchestration in a toy O-RAN cell-free network (3 O-RUs × 0–4 antennas,
4 UEs, 300,125 configurations), inspired by arXiv:2612.38847 (EACTRL).
Only the abstract was read; the original model and numbers are not
reproduced. Findings: the optimum switches off two of three O-RUs and
consolidates on the central one (power 12 vs 32 all-on at SE target
1/4, saving exactly 5/8); the Pareto frontier has a cliff (budgets
13–18 buy no extra SE); greedy savings from all-on stalls at nearly
twice the optimal power; nearest-only association self-inflicts
interference (min-SE 1/6 vs 1 at equal power); feasible configurations
shrink from 20.1% to 0.24% as the SE target rises; optimal power grows
sublinearly with load; and the abstract's 86.3% training-time saving
over 22 configurations is a 1000/137 ≈ 7.30× speedup.
