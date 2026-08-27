# EDA cake — phân tích sâu nhóm feature discrete

Bộ công cụ phân nhóm và phân tích khối feature discrete theo **ba trục độc lập**,
mỗi feature mang một nhãn trên mỗi trục:

| Trục | Câu hỏi nó trả lời | Nhóm |
|---|---|---|
| **Missing tier** | Bao nhiêu phần trăm hồ sơ có dữ liệu này? | `M0 … M99` |
| **Shape** | Giá trị có dạng phân phối gì? | Binary / Count / Temporal count / Score / Technical-ID |
| **Semantic** | Dữ liệu đến từ nguồn nào? | Karma, KQ, KQC, Anti-fraud, Network, Phone identity, Blacklist, Rejection, PDL … |

Giá trị của phân tích **không** nằm ở từng trục riêng lẻ mà ở giao của chúng — xem
phần 4 của báo cáo sinh ra.

## Chạy

```bash
pip install -r requirements.txt

python scripts/run_group_analysis.py \
    --input  data/discrete_block.parquet \
    --target target \
    --exclude application_id \
    --outdir reports/
```

Đầu ra trong `--outdir`:

- `group_analysis.md` — báo cáo đầy đủ 8 phần
- `feature_labels.csv` — nhãn ba trục cho từng feature
- `feature_profiles.csv` — thống kê mô tả theo từng shape
- `missingness_structure.csv` — mỗi tier là một nguồn hay nhiều nguồn
- `semantic_spread.csv` — mỗi họ trải trên bao nhiêu tier
- `feature_iv.csv` — phân rã IV thành phần presence và phần value
- `quality_flags.csv` — feature cần loại hoặc review
- `crosstab_*.csv` — ba bảng chéo giữa các trục

Không có target thì bỏ `--target`; toàn bộ phần IV được lược, các phần còn lại vẫn chạy.

## Không có dữ liệu thật trong repo

Repo này không chứa bảng feature thật. `scripts/make_synthetic_data.py` sinh dữ liệu
tổng hợp **mô phỏng đúng cấu trúc** đã mô tả — cùng các anchor missing, cùng shape,
cùng họ semantic, và quan trọng nhất là **missing theo nguồn** (các feature cùng một
bảng upstream thì null trên cùng tập dòng):

```bash
python scripts/make_synthetic_data.py --rows 40000 --out data/synthetic_discrete_block.parquet
python scripts/run_group_analysis.py --input data/synthetic_discrete_block.parquet \
    --target target --exclude application_id --outdir reports/
```

`reports/group_analysis.md` trong repo được sinh từ dữ liệu tổng hợp này. **Các con số
trong đó chỉ để minh họa đường ống chạy được**; trỏ CLI vào bảng thật để có số thật.

## Ba quyết định phương pháp đáng chú ý

**Tương quan chỉ tính trên các dòng cả hai feature cùng có mặt.** Nếu tính trên toàn
bộ dòng, việc hai feature cùng null sẽ giả dạng thành tương quan cao và toàn bộ bảng
trùng lặp trở nên vô nghĩa.

**IV được tách thành `iv_presence` và `iv_value`.** `iv_presence` là IV của chính cờ
nhị phân "có bản ghi hay không", tính **cả hai phía** của phép chia. Nếu chỉ lấy đóng
góp của riêng bin MISSING thì ở tier 95% missing con số đó bị triệt tiêu — bin đó chứa
95% cả good lẫn bad nên WoE gần 0, bất kể 5% còn lại phân tách sắc đến đâu.

**Shape suy ra từ hai nguồn bằng chứng: tên cột và phân phối giá trị.** Khi mâu thuẫn,
giá trị thắng ở nhãn Binary/Technical (đó là tính chất cấu trúc), tên thắng ở phân biệt
Count vs Temporal count (chỉ tên mới mang cửa sổ thời gian). Các trường hợp còn lại
được liệt kê riêng trong báo cáo để review — đó thường là chỗ tên cột nói dối về nội dung.

## Test

```bash
python -m pytest tests/ -q
```

Test dựng dữ liệu có cấu trúc **đã biết trước** rồi kiểm tra đường ống khôi phục lại
đúng cấu trúc đó, thay vì chốt cứng vào những con số mà code tình cờ sinh ra.
