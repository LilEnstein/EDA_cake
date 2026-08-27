# Phân tích sâu nhóm feature discrete

**Quy mô:** 46 feature × 40,000 dòng · target = `target`

> Số liệu dưới đây sinh từ dữ liệu tổng hợp mô phỏng đúng cấu trúc của khối feature (cùng anchor missing, cùng shape, cùng họ semantic, missing theo nguồn). Trỏ CLI vào bảng thật để có số thật.

Ba trục phân nhóm được áp dụng **độc lập**, mỗi feature mang một nhãn trên mỗi trục. Giá trị của phân tích không nằm ở từng trục riêng lẻ mà ở **giao của chúng** — phần 4 là kết luận chính.

## 1. Trục MISSING — nhóm theo cùng % missing

Mỗi feature được snap về anchor gần nhất; biên giữa các tier là trung điểm giữa hai anchor liền kề nên việc phân nhóm tái lập được khi population dịch nhẹ.

| tier | anchor% | feature mẫu | n_feat | missing thực tế | n_block null | structural | usability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0.0 | enq_30d | 6 | 0.0–0.0% | 1 | có | core |
| M12 | 12.0 | k_ev_30d | 5 | 12.0–12.0% | 1 | có | core |
| M33 | 33.0 | kq_n_30d | 6 | 33.0–35.0% | 2 | không | core |
| M43 | 43.0 | af_scoring_num_org | 3 | 43.0–43.0% | 1 | có | conditional |
| M52 | 52.0 | af_antifraud_num_org | 3 | 52.0–52.0% | 1 | có | conditional |
| M56 | 56.0 | M2I_idmatched_proc | 5 | 56.0–57.0% | 2 | không | conditional |
| M77 | 77.0 | ua_chrome_major | 3 | 77.0–77.0% | 1 | có | sparse |
| M88 | 88.0 | ANTIFRAUD_ins_numOrg | 3 | 88.0–88.0% | 1 | có | sparse |
| M90+ | 90.0 | af_credit_num_org | 5 | 90.0–91.0% | 2 | không | rare_event |
| M95+ | 95.0 | bl_pdl_maxdpd | 5 | 95.0–96.5% | 3 | không | rare_event |
| M99 | 99.0 | BLACKLIST_fe_batch_id | 2 | 99.0–99.0% | 1 | có | drop_candidate |

**Đọc bảng này thế nào.** Cột `n_block null` là số pattern null *khác nhau* bên trong tier. Bằng 1 nghĩa là cả tier null trên đúng cùng tập dòng → tier đó là **một nguồn upstream duy nhất**, và toàn bộ missing của nó được thay thế bởi **một** cờ presence. Lớn hơn 1 nghĩa là tier chỉ trùng nhau về *tỷ lệ* missing chứ không trùng về *dòng nào* missing — không được impute chung.

- **M0** (core) — Luôn có mặt. Dùng trực tiếp làm biến số học, không cần xử lý gì thêm.
- **M12** (core) — Phủ gần như toàn bộ. Impute kèm một cờ missing là đủ.
- **M33** (core) — Độ phủ vẫn đủ để thống kê theo từng bin.
- **M43** (conditional) — Khoảng một nửa hồ sơ. Missing gần như chắc chắn mang tính cấu trúc.
- **M52** (conditional) — Độ phủ thiểu số; để MISSING thành một bin WoE riêng thay vì impute.
- **M56** (conditional) — Độ phủ thiểu số; cần kiểm tra xem cả tier có phải một khóa join duy nhất không.
- **M77** (sparse) — Chỉ khoảng một phần tư số dòng. Giá trị nằm chủ yếu ở cờ presence.
- **M88** (sparse) — Tier sự kiện hiếm. Nhị phân hóa thay vì mô hình hóa giá trị thô.
- **M90+** (rare_event) — Dưới 1/10 số dòng. Chỉ giữ dạng cờ, trừ khi lift rất cao.
- **M95+** (rare_event) — Ngữ nghĩa danh sách hit: có mặt mới là tín hiệu, giá trị chỉ là thứ yếu.
- **M99** (drop_candidate) — Coi như rỗng. Chỉ giữ nếu là trường phục vụ audit/lineage.

## 2. Trục SHAPE — nhóm theo dạng phân phối

| shape | feature mẫu | n_feat | missing min% | missing max% | unique trung vị | trải trên n_tier |
| --- | --- | --- | --- | --- | --- | --- |
| Binary | flag_rej_hit | 4 | 0.0 | 96.5 | 2.0 | 4 |
| Count | n_flags | 13 | 0.0 | 96.0 | 13.0 | 9 |
| Temporal count | kq_n_30d | 19 | 0.0 | 96.0 | 11.0 | 9 |
| Score | ANTIFRAUD_percentile | 5 | 12.0 | 88.0 | 22800.0 | 5 |
| Technical/ID | BLACKLIST_fe_batch_id | 5 | 56.0 | 99.0 | 9152.0 | 3 |

Shape được suy ra từ **hai nguồn bằng chứng**: pattern tên và phân phối giá trị thực tế. Khi hai nguồn mâu thuẫn, giá trị thắng ở nhãn Binary/Technical (đó là tính chất cấu trúc), tên thắng ở phân biệt Count vs Temporal count (chỉ tên mới mang cửa sổ thời gian).

## 3. Trục SEMANTIC — nhóm theo họ nguồn dữ liệu

Thứ tự match là **prefix dài trước**: `kqc_` phải test trước `kq_`, `afup_`/`afc_` trước `af_`, `k_npdl_`/`kg_pdl_` trước `k_` — nếu không prefix ngắn sẽ nuốt prefix dài.

| semantic | n_features | n_tiers_spanned | missing_pct_min | missing_pct_max | missing_pct_range | tiers | single_source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Anti-fraud | 11 | 4 | 43.0 | 90.0 | 47.0 | M43, M52, M88, M90+ | False |
| Blacklist | 3 | 2 | 96.5 | 99.0 | 2.5 | M95+, M99 | False |
| KQ | 4 | 1 | 33.0 | 33.0 | 0.0 | M33 | True |
| KQC | 2 | 1 | 35.0 | 35.0 | 0.0 | M33 | True |
| PDL | 4 | 1 | 95.0 | 96.0 | 1.0 | M95+ | True |
| Phone identity | 3 | 1 | 91.0 | 91.0 | 0.0 | M90+ | True |
| Karma | 5 | 1 | 12.0 | 12.0 | 0.0 | M12 | True |
| Network | 3 | 1 | 57.0 | 57.0 | 0.0 | M56 | True |
| Rejection | 2 | 1 | 0.0 | 0.0 | 0.0 | M0 | True |
| Enquiry | 3 | 1 | 0.0 | 0.0 | 0.0 | M0 | True |
| Identity match | 2 | 1 | 56.0 | 56.0 | 0.0 | M56 | True |
| Device/UA | 3 | 1 | 77.0 | 77.0 | 0.0 | M77 | True |
| Cross-family aggregate | 1 | 1 | 0.0 | 0.0 | 0.0 | M0 | True |

**`n_tiers_spanned` là cột quan trọng nhất của trục này.** Họ nào nằm gọn trong 1 tier thì đến từ đúng một bảng và xử lý được như một khối. Họ nào trải trên nhiều tier thực chất là **nhiều sub-source dùng chung tiền tố tên** — impute hay gắn cờ cho cả họ là sai.

### Khoảng trống so với spec ban đầu

Spec liệt kê 9 họ, nhưng dữ liệu còn các họ sau chưa được khai báo — chúng đang bị bỏ rơi khỏi mọi quy tắc xử lý theo họ:

- **Cross-family aggregate** (1 feature) — NOT in the declared spec: roll-ups computed over other families.
- **Device/UA** (3 feature) — NOT in the declared spec: user-agent parsing block.
- **Enquiry** (3 feature) — NOT in the declared spec: enq_* is its own M0 source.
- **Identity match** (2 feature) — NOT in the declared spec: M2I_* identity-matching block.

## 4. Giao ba trục — kết luận chính

### 4.1 Missing tier × Semantic family

| missing_tier | PDL | KQC | KQ | Karma | Phone identity | Anti-fraud | Network | Blacklist | Rejection | Enquiry | Identity match | Device/UA | Cross-family aggregate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 3 | 0 | 0 | 1 |
| M12 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| M33 | 0 | 2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| M43 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| M52 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| M56 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 2 | 0 | 0 |
| M77 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| M88 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| M90+ | 0 | 0 | 0 | 0 | 3 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| M95+ | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| M99 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |

- **6/11 tier là thuần một họ** → với các tier này, `missing tier` và `semantic family` là **hai tên gọi của cùng một thứ**, giữ cả hai làm nhóm là thừa.
- **5 tier trộn nhiều họ** — đây là các tier mà % missing trùng nhau chỉ do ngẫu nhiên:

| missing_tier | n_features | dominant_semantic | purity_pct | semantic_mix |
| --- | --- | --- | --- | --- |
| M0 | 6 | Enquiry | 50.0 | Enquiry:3, Rejection:2, Cross-family aggregate:1 |
| M33 | 6 | KQ | 66.7 | KQ:4, KQC:2 |
| M56 | 5 | Network | 60.0 | Network:3, Identity match:2 |
| M90+ | 5 | Phone identity | 60.0 | Phone identity:3, Anti-fraud:2 |
| M95+ | 5 | PDL | 80.0 | PDL:4, Blacklist:1 |

Chiều ngược lại quan trọng hơn: các họ sau **không** gói gọn trong một tier, nghĩa là % missing bị quyết định bởi **sub-source** chứ không phải bởi họ:

| semantic | n_features | n_tiers_spanned | missing_pct_min | missing_pct_max | tiers |
| --- | --- | --- | --- | --- | --- |
| Anti-fraud | 11 | 4 | 43.0 | 90.0 | M43, M52, M88, M90+ |
| Blacklist | 3 | 2 | 96.5 | 99.0 | M95+, M99 |

> Hệ quả thực hành: quy tắc kiểu "impute toàn bộ `af_*` bằng 0" là sai — các nhánh `af_*` nằm ở những tier rất khác nhau và null của chúng không xảy ra trên cùng tập dòng.

### 4.2 Missing tier × Shape

| missing_tier | Binary | Count | Temporal count | Score | Technical/ID |
| --- | --- | --- | --- | --- | --- |
| M0 | 1 | 1 | 4 | 0 | 0 |
| M12 | 0 | 1 | 3 | 1 | 0 |
| M33 | 0 | 1 | 4 | 1 | 0 |
| M43 | 0 | 1 | 1 | 1 | 0 |
| M52 | 0 | 2 | 1 | 0 | 0 |
| M56 | 0 | 1 | 2 | 1 | 1 |
| M77 | 1 | 0 | 0 | 0 | 2 |
| M88 | 0 | 1 | 1 | 1 | 0 |
| M90+ | 1 | 2 | 2 | 0 | 0 |
| M95+ | 1 | 3 | 1 | 0 | 0 |
| M99 | 0 | 0 | 0 | 0 | 2 |

### 4.3 Semantic × Shape

| semantic | Binary | Count | Temporal count | Score | Technical/ID |
| --- | --- | --- | --- | --- | --- |
| PDL | 0 | 3 | 1 | 0 | 0 |
| KQC | 0 | 0 | 1 | 1 | 0 |
| KQ | 0 | 1 | 3 | 0 | 0 |
| Karma | 0 | 1 | 3 | 1 | 0 |
| Phone identity | 1 | 1 | 1 | 0 | 0 |
| Anti-fraud | 0 | 5 | 4 | 2 | 0 |
| Network | 0 | 1 | 2 | 0 | 0 |
| Blacklist | 1 | 0 | 0 | 0 | 2 |
| Rejection | 1 | 0 | 1 | 0 | 0 |
| Enquiry | 0 | 0 | 3 | 0 | 0 |
| Identity match | 0 | 0 | 0 | 1 | 1 |
| Device/UA | 1 | 0 | 0 | 0 | 2 |
| Cross-family aggregate | 0 | 1 | 0 | 0 | 0 |

## 5. Trùng lặp trong nhóm

| trục | nhóm | n_feat | n_cụm | giữ lại | giảm % |
| --- | --- | --- | --- | --- | --- |
| missing_tier | M0 | 6 | 5 | 5 | 17 |
| shape | Temporal count | 19 | 18 | 18 | 5 |
| missing_tier | M12 | 5 | 5 | 5 | 0 |
| missing_tier | M33 | 6 | 6 | 6 | 0 |
| missing_tier | M56 | 5 | 5 | 5 | 0 |
| missing_tier | M90+ | 5 | 5 | 5 | 0 |
| missing_tier | M43 | 3 | 3 | 3 | 0 |
| missing_tier | M95+ | 5 | 5 | 5 | 0 |
| missing_tier | M52 | 3 | 3 | 3 | 0 |
| missing_tier | M77 | 3 | 3 | 3 | 0 |
| missing_tier | M88 | 3 | 3 | 3 | 0 |
| missing_tier | M99 | 2 | 2 | 2 | 0 |
| shape | Count | 13 | 13 | 13 | 0 |
| shape | Score | 5 | 5 | 5 | 0 |
| shape | Technical/ID | 5 | 5 | 5 | 0 |
| shape | Binary | 4 | 4 | 4 | 0 |
| semantic | Anti-fraud | 11 | 11 | 11 | 0 |
| semantic | Karma | 5 | 5 | 5 | 0 |
| semantic | PDL | 4 | 4 | 4 | 0 |
| semantic | KQ | 4 | 4 | 4 | 0 |
| semantic | Phone identity | 3 | 3 | 3 | 0 |
| semantic | Network | 3 | 3 | 3 | 0 |
| semantic | Blacklist | 3 | 3 | 3 | 0 |
| semantic | Enquiry | 3 | 3 | 3 | 0 |
| semantic | Device/UA | 3 | 3 | 3 | 0 |


_... 3 dòng còn lại, xem file CSV kèm theo._

Tương quan chỉ được tính trên các dòng **cả hai feature cùng có mặt**. Nếu tính trên toàn bộ dòng, việc hai feature cùng null sẽ giả dạng thành tương quan cao và toàn bộ bảng này sẽ vô nghĩa.

**Các cặp trùng lặp mạnh nhất trong từng họ** (top 3 mỗi họ) — đây là danh sách cụ thể để quyết định bỏ feature nào:

| họ | feature A | feature B | phương pháp | liên hệ | n chung |
| --- | --- | --- | --- | --- | --- |
| Karma | k_ev_365d | k_ev_90d | spearman_abs | 0.597 | 35200 |
| KQ | kq_n_365d | kq_n_90d | spearman_abs | 0.594 | 26800 |
| Enquiry | enq_365d | enq_90d | spearman_abs | 0.588 | 40000 |
| Karma | k_ev_365d | karma_num_org | spearman_abs | 0.555 | 35200 |
| KQ | kq_n_365d | kq_num_org | spearman_abs | 0.554 | 26800 |
| Karma | k_ev_30d | k_ev_90d | spearman_abs | 0.486 | 35200 |
| Enquiry | enq_30d | enq_90d | spearman_abs | 0.485 | 40000 |
| Network | lnk_deg_30d | nc_deg_90d | spearman_abs | 0.482 | 17200 |
| KQ | kq_n_30d | kq_n_90d | spearman_abs | 0.478 | 26800 |
| Network | lnk_num_org | nc_deg_90d | spearman_abs | 0.429 | 17200 |
| Anti-fraud | af_antifraud_num_org | afc_num_org | spearman_abs | 0.419 | 19200 |
| Anti-fraud | af_credit_n_90d | af_credit_num_org | spearman_abs | 0.400 | 4000 |
| Anti-fraud | af_antifraud_n_90d | af_antifraud_num_org | spearman_abs | 0.398 | 19200 |
| Enquiry | enq_30d | enq_365d | spearman_abs | 0.360 | 40000 |
| Network | lnk_deg_30d | lnk_num_org | spearman_abs | 0.272 | 17200 |
| Phone identity | afup_hit_30d | afup_num_org | spearman_abs | 0.258 | 3600 |
| PDL | bl_pdl_maxdpd | k_npdl_n_90d | spearman_abs | 0.063 | 770 |
| Blacklist | BLACKLIST_fe_batch_id | BLACKLIST_fe_src | spearman_abs | 0.045 | 400 |
| PDL | bl_pdl_num_org | kg_pdl_maxdpd | spearman_abs | 0.039 | 770 |
| PDL | bl_pdl_maxdpd | bl_pdl_num_org | spearman_abs | 0.038 | 2000 |
| Phone identity | afup_flag | afup_num_org | spearman_abs | 0.029 | 3600 |
| KQC | kqc_n_30d | kqc_score_pct | spearman_abs | 0.013 | 26000 |
| Device/UA | ua_is_mobile | ua_os_version | spearman_abs | 0.013 | 9200 |
| Device/UA | ua_chrome_major | ua_os_version | spearman_abs | 0.013 | 9200 |
| Rejection | flag_rej_hit | rej_cnt_365d | spearman_abs | 0.008 | 40000 |


_... 3 dòng còn lại, xem file CSV kèm theo._

Các cửa sổ thời gian lồng nhau (`*_30d` ⊂ `*_90d` ⊂ `*_365d`) là nguồn trùng lặp lớn nhất và cũng dễ xử lý nhất: giữ cửa sổ dài nhất làm mức nền, và thay các cửa sổ ngắn bằng **tỷ lệ** so với nó (`n_30d / n_365d`) — tỷ lệ mang thông tin về xu hướng gần đây mà mức tuyệt đối không có.

## 6. Missing có phải là tín hiệu không? (phân rã IV)

IV của mỗi feature được tách làm hai phần: `iv_presence` — IV của chính cờ nhị phân *có bản ghi hay không* (tính cả hai phía của phép chia), và `iv_value` — phần đến từ **giá trị**, tính riêng trên các dòng có mặt.

**Top 20 theo IV tổng:**

| feature | iv_total | iv_presence | iv_value | presence_share_of_iv | n_obs | strength |
| --- | --- | --- | --- | --- | --- | --- |
| rej_cnt_365d | 0.4068 | 0.0000 | 0.4068 | 0.0000 | 40000 | strong |
| enq_365d | 0.3993 | 0.0000 | 0.3993 | 0.0000 | 40000 | strong |
| enq_90d | 0.3178 | 0.0000 | 0.3178 | 0.0000 | 40000 | strong |
| enq_30d | 0.2752 | 0.0000 | 0.2752 | 0.0000 | 40000 | medium |
| bl_pdl_maxdpd | 0.2008 | 0.2000 | 0.0043 | 99.6019 | 2000 | medium |
| bl_pdl_num_org | 0.2008 | 0.2000 | 0.0044 | 99.6022 | 2000 | medium |
| bl_hit_flag | 0.1900 | 0.1897 | 0.0039 | 99.8056 | 1400 | medium |
| kg_pdl_maxdpd | 0.1755 | 0.1736 | 0.0207 | 98.8894 | 1600 | medium |
| k_npdl_n_90d | 0.1742 | 0.1736 | 0.0022 | 99.6143 | 1600 | medium |
| afup_num_org | 0.1354 | 0.1342 | 0.0068 | 99.0945 | 3600 | medium |
| afup_hit_30d | 0.1346 | 0.1342 | 0.0012 | 99.6974 | 3600 | medium |
| afup_flag | 0.1344 | 0.1342 | 0.0006 | 99.8841 | 3600 | medium |
| k_ev_365d | 0.1217 | 0.0033 | 0.1335 | 2.7346 | 35200 | medium |
| k_ev_90d | 0.1042 | 0.0033 | 0.1137 | 3.1949 | 35200 | medium |
| karma_num_org | 0.0813 | 0.0033 | 0.0878 | 4.0973 | 35200 | weak |
| k_ev_30d | 0.0781 | 0.0033 | 0.0842 | 4.2641 | 35200 | weak |
| ANTIFRAUD_percentile | 0.0696 | 0.0688 | 0.0021 | 98.8278 | 4800 | weak |
| ANTIFRAUD_ins_n_30d | 0.0695 | 0.0688 | 0.0035 | 98.9701 | 4800 | weak |
| ANTIFRAUD_ins_numOrg | 0.0693 | 0.0688 | 0.0018 | 99.2544 | 4800 | weak |
| af_credit_num_org | 0.0659 | 0.0652 | 0.0040 | 98.8131 | 4000 | weak |

**18 feature có trên 70% IV đến từ presence** — với những feature này, giá trị gần như không thêm gì so với một cờ nhị phân. Thay chúng bằng cờ presence vừa giữ nguyên sức phân biệt vừa loại bỏ toàn bộ vấn đề impute:

| feature | iv_total | iv_presence | iv_value | presence_share_of_iv | missing_woe |
| --- | --- | --- | --- | --- | --- |
| bl_pdl_maxdpd | 0.2008 | 0.2000 | 0.0043 | 99.6019 | -0.1307 |
| bl_pdl_num_org | 0.2008 | 0.2000 | 0.0044 | 99.6022 | -0.1307 |
| bl_hit_flag | 0.1900 | 0.1897 | 0.0039 | 99.8056 | -0.1068 |
| kg_pdl_maxdpd | 0.1755 | 0.1736 | 0.0207 | 98.8894 | -0.1084 |
| k_npdl_n_90d | 0.1742 | 0.1736 | 0.0022 | 99.6143 | -0.1085 |
| afup_num_org | 0.1354 | 0.1342 | 0.0068 | 99.0945 | -0.1382 |
| afup_hit_30d | 0.1346 | 0.1342 | 0.0012 | 99.6974 | -0.1381 |
| afup_flag | 0.1344 | 0.1342 | 0.0006 | 99.8841 | -0.1380 |
| ANTIFRAUD_percentile | 0.0696 | 0.0688 | 0.0021 | 98.8278 | -0.1101 |
| ANTIFRAUD_ins_n_30d | 0.0695 | 0.0688 | 0.0035 | 98.9701 | -0.1098 |
| ANTIFRAUD_ins_numOrg | 0.0693 | 0.0688 | 0.0018 | 99.2544 | -0.1099 |
| af_credit_num_org | 0.0659 | 0.0652 | 0.0040 | 98.8131 | -0.0970 |
| af_credit_n_90d | 0.0658 | 0.0652 | 0.0033 | 98.9519 | -0.0970 |
| M2I_idmatched_score | 0.0399 | 0.0379 | 0.0055 | 95.1190 | 0.1609 |
| M2I_idmatched_proc | 0.0393 | 0.0379 | 0.0041 | 96.5008 | 0.1609 |
| af_antifraud_n_90d | 0.0335 | 0.0235 | 0.0195 | 70.2417 | -0.1558 |
| afc_num_org | 0.0303 | 0.0235 | 0.0132 | 77.6288 | -0.1558 |
| af_antifraud_num_org | 0.0285 | 0.0235 | 0.0097 | 82.5049 | -0.1558 |

**IV trung vị theo tier** — cho thấy sparse không đồng nghĩa với vô dụng. `value_iv_median` để trống khi không feature nào trong tier đủ số dòng quan sát để IV theo giá trị có ý nghĩa:

| missing_tier | n_feat | iv_median | iv_max | value_iv_median | n_value_iv_reliable | presence_share_median |
| --- | --- | --- | --- | --- | --- | --- |
| M0 | 6 | 0.2965 | 0.4068 | 0.2965 | 6 | 0.0000 |
| M12 | 5 | 0.0813 | 0.1217 | 0.0878 | 5 | 4.0973 |
| M33 | 6 | 0.0394 | 0.0514 | 0.0574 | 6 | 1.8156 |
| M43 | 3 | 0.0231 | 0.0263 | 0.0136 | 3 | 65.0616 |
| M52 | 3 | 0.0303 | 0.0335 | 0.0132 | 3 | 77.6288 |
| M56 | 5 | 0.0093 | 0.0399 | 0.0009 | 5 | 96.5008 |
| M77 | 3 | 0.0054 | 0.0057 | 0.0048 | 3 | 82.7392 |
| M88 | 3 | 0.0695 | 0.0696 | 0.0021 | 3 | 98.9701 |
| M90+ | 5 | 0.1344 | 0.1354 | 0.0033 | 5 | 99.0945 |
| M95+ | 5 | 0.1900 | 0.2008 | 0.0043 | 5 | 99.6022 |
| M99 | 2 | 0.0016 | 0.0018 |  | 0 | 0.0044 |

## 7. Feature cần loại hoặc review

| feature | missing_tier | shape | semantic | verdict | reasons |
| --- | --- | --- | --- | --- | --- |
| M2I_idmatched_proc | M56 | Technical/ID | Identity match | review | identifier-like cardinality (no predictive content) |
| ua_chrome_major | M77 | Technical/ID | Device/UA | review | identifier-like cardinality (no predictive content) |
| ua_os_version | M77 | Technical/ID | Device/UA | review | identifier-like cardinality (no predictive content) |
| BLACKLIST_fe_batch_id | M99 | Technical/ID | Blacklist | review | identifier-like cardinality (no predictive content); M99 tier: <1% coverage |
| BLACKLIST_fe_src | M99 | Technical/ID | Blacklist | review | identifier-like cardinality (no predictive content); M99 tier: <1% coverage |

## 8. Chiến lược xử lý theo nhóm

### Theo tier missing

**M0** (6 feature)

- Missing mang tính cấu trúc: cả 6 feature cùng null trên đúng một tập dòng. Thay 6 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho tier này.
- Độ phủ cho phép dùng trực tiếp dạng số; impute kèm cờ missing.
- Trùng lặp: 6 feature gom còn 5 đại diện (giảm 17%) ở ngưỡng liên hệ đang dùng.

**M33** (6 feature)

- Tier này tách thành 2 pattern null khác nhau - KHÔNG phải một nguồn upstream duy nhất. Cần một cờ presence cho mỗi block (block lớn nhất có 4 feature).
- Độ phủ cho phép dùng trực tiếp dạng số; impute kèm cờ missing.

**M12** (5 feature)

- Missing mang tính cấu trúc: cả 5 feature cùng null trên đúng một tập dòng. Thay 5 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho tier này.
- Độ phủ cho phép dùng trực tiếp dạng số; impute kèm cờ missing.

**M56** (5 feature)

- Tier này tách thành 2 pattern null khác nhau - KHÔNG phải một nguồn upstream duy nhất. Cần một cờ presence cho mỗi block (block lớn nhất có 3 feature).
- Độ phủ thiểu số: để MISSING thành một bin WoE riêng thay vì impute về một con số.
- 97% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

**M90+** (5 feature)

- Tier này tách thành 2 pattern null khác nhau - KHÔNG phải một nguồn upstream duy nhất. Cần một cờ presence cho mỗi block (block lớn nhất có 3 feature).
- Quá thưa để mô hình hóa giá trị: nhị phân hóa thành cờ presence/hit và roll-up theo họ.
- 99% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

**M95+** (5 feature)

- Tier này tách thành 3 pattern null khác nhau - KHÔNG phải một nguồn upstream duy nhất. Cần một cờ presence cho mỗi block (block lớn nhất có 2 feature).
- Quá thưa để mô hình hóa giá trị: nhị phân hóa thành cờ presence/hit và roll-up theo họ.
- 100% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

**M43** (3 feature)

- Missing mang tính cấu trúc: cả 3 feature cùng null trên đúng một tập dòng. Thay 3 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho tier này.
- Độ phủ thiểu số: để MISSING thành một bin WoE riêng thay vì impute về một con số.

**M52** (3 feature)

- Missing mang tính cấu trúc: cả 3 feature cùng null trên đúng một tập dòng. Thay 3 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho tier này.
- Độ phủ thiểu số: để MISSING thành một bin WoE riêng thay vì impute về một con số.
- 78% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

**M77** (3 feature)

- Missing mang tính cấu trúc: cả 3 feature cùng null trên đúng một tập dòng. Thay 3 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho tier này.
- Quá thưa để mô hình hóa giá trị: nhị phân hóa thành cờ presence/hit và roll-up theo họ.
- 83% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

**M88** (3 feature)

- Missing mang tính cấu trúc: cả 3 feature cùng null trên đúng một tập dòng. Thay 3 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho tier này.
- Quá thưa để mô hình hóa giá trị: nhị phân hóa thành cờ presence/hit và roll-up theo họ.
- 99% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

**M99** (2 feature)

- Missing mang tính cấu trúc: cả 2 feature cùng null trên đúng một tập dòng. Thay 2 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho tier này.
- Loại khỏi ma trận mô hình; chỉ giữ nếu là cột phục vụ audit/lineage.

### Theo shape

**Temporal count** (19 feature)

- Cắt ngọn ở p99 và giữ cửa sổ trong tên; so sánh giữa các cửa sổ bằng TỶ LỆ, không bằng mức tuyệt đối.
- Trùng lặp: 19 feature gom còn 18 đại diện (giảm 5%) ở ngưỡng liên hệ đang dùng.

**Count** (13 feature)

- Cắt ngọn ở p99 và thêm cờ is_zero; count bị dồn về 0 rất mạnh nên trung bình thô gây hiểu nhầm.
- 95% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

**Score** (5 feature)

- Bin về WoE - thang điểm thô không so sánh được giữa các nguồn khác nhau.

**Technical/ID** (5 feature)

- Loại khỏi mô hình; chỉ giữ để join và truy vết nguồn.
- Tuyệt đối không đưa vào mô hình cây - chúng rò rỉ danh tính batch/lần chạy, không phải hành vi của khách hàng.
- 79% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

**Binary** (4 feature)

- Giữ nguyên 0/1, không impute - null ở đây nghĩa là 'chưa được đánh giá', tức một trạng thái thứ ba chứ không phải giá trị thiếu.
- 98% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

### Theo họ semantic

**Anti-fraud** (11 feature)

- Họ này tách thành 4 pattern null khác nhau - KHÔNG phải một nguồn upstream duy nhất. Cần một cờ presence cho mỗi block (block lớn nhất có 3 feature).
- Họ này trải trên 4 tier missing (43%-90%): phải coi là nhiều sub-source chứ không phải một khối. Không impute cả họ như một đơn vị.
- 83% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

**Karma** (5 feature)

- Missing mang tính cấu trúc: cả 5 feature cùng null trên đúng một tập dòng. Thay 5 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho họ này.

**PDL** (4 feature)

- Họ này tách thành 2 pattern null khác nhau - KHÔNG phải một nguồn upstream duy nhất. Cần một cờ presence cho mỗi block (block lớn nhất có 2 feature).
- Dựng biến roll-up ở mức họ (cờ any-hit + tổng count) làm biến đại diện DÀY thay cho các thành viên thưa.
- 100% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

**KQ** (4 feature)

- Missing mang tính cấu trúc: cả 4 feature cùng null trên đúng một tập dòng. Thay 4 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho họ này.

**Phone identity** (3 feature)

- Missing mang tính cấu trúc: cả 3 feature cùng null trên đúng một tập dòng. Thay 3 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho họ này.
- Dựng biến roll-up ở mức họ (cờ any-hit + tổng count) làm biến đại diện DÀY thay cho các thành viên thưa.
- 100% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

**Network** (3 feature)

- Missing mang tính cấu trúc: cả 3 feature cùng null trên đúng một tập dòng. Thay 3 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho họ này.
- Dựng biến roll-up ở mức họ (cờ any-hit + tổng count) làm biến đại diện DÀY thay cho các thành viên thưa.
- 97% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

**Blacklist** (3 feature)

- Họ này tách thành 2 pattern null khác nhau - KHÔNG phải một nguồn upstream duy nhất. Cần một cờ presence cho mỗi block (block lớn nhất có 2 feature).
- Họ này trải trên 2 tier missing (96%-99%): phải coi là nhiều sub-source chứ không phải một khối. Không impute cả họ như một đơn vị.
- Dựng biến roll-up ở mức họ (cờ any-hit + tổng count) làm biến đại diện DÀY thay cho các thành viên thưa.

**Enquiry** (3 feature)

- Missing mang tính cấu trúc: cả 3 feature cùng null trên đúng một tập dòng. Thay 3 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho họ này.

**Device/UA** (3 feature)

- Missing mang tính cấu trúc: cả 3 feature cùng null trên đúng một tập dòng. Thay 3 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho họ này.
- Dựng biến roll-up ở mức họ (cờ any-hit + tổng count) làm biến đại diện DÀY thay cho các thành viên thưa.
- 83% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

**KQC** (2 feature)

- Missing mang tính cấu trúc: cả 2 feature cùng null trên đúng một tập dòng. Thay 2 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho họ này.

**Rejection** (2 feature)

- Missing mang tính cấu trúc: cả 2 feature cùng null trên đúng một tập dòng. Thay 2 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho họ này.

**Identity match** (2 feature)

- Missing mang tính cấu trúc: cả 2 feature cùng null trên đúng một tập dòng. Thay 2 chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho họ này.
- Dựng biến roll-up ở mức họ (cờ any-hit + tổng count) làm biến đại diện DÀY thay cho các thành viên thưa.
- 96% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô.

