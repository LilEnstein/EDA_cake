"""Markdown report writer for the three-axis group analysis."""

from __future__ import annotations

import io

import pandas as pd

from .taxonomy import MISSING_TIERS, SEMANTIC_FAMILIES, SHAPE_EXEMPLARS, tier_info


def _md(df: pd.DataFrame, floatfmt: str = "{:.2f}", max_rows: int | None = None) -> str:
    if df is None or df.empty:
        return "_(khong co du lieu)_\n"
    view = df if max_rows is None else df.head(max_rows)
    out = view.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
        else:
            out[c] = out[c].astype(str)
    header = "| " + " | ".join(str(c) for c in out.columns) + " |"
    sep = "| " + " | ".join("---" for _ in out.columns) + " |"
    body = "\n".join("| " + " | ".join(r) + " |" for r in out.astype(str).to_numpy())
    tail = ""
    if max_rows is not None and len(df) > max_rows:
        tail = f"\n\n_... {len(df) - max_rows} dòng còn lại, xem file CSV kèm theo._\n"
    return "\n".join([header, sep, body]) + "\n" + tail


def _crosstab_md(ct: pd.DataFrame) -> str:
    ct = ct.loc[:, (ct != 0).any(axis=0)]
    ct = ct.loc[(ct != 0).any(axis=1), :]
    reset = ct.reset_index()
    return _md(reset, floatfmt="{:.0f}")


def write_report(result: dict, out_path: str, data_note: str = "") -> str:
    labels = result["labels"]
    buf = io.StringIO()
    w = buf.write

    n_feat = len(labels)
    n_rows = result["n_rows"]

    w("# Phân tích sâu nhóm feature discrete\n\n")
    w(f"**Quy mô:** {n_feat} feature × {n_rows:,} dòng")
    if result.get("target_col"):
        w(f" · target = `{result['target_col']}`")
    w("\n\n")
    if data_note:
        w(f"> {data_note}\n\n")

    w("Ba trục phân nhóm được áp dụng **độc lập**, mỗi feature mang một nhãn trên mỗi trục. "
      "Giá trị của phân tích không nằm ở từng trục riêng lẻ mà ở **giao của chúng** — "
      "phần 4 là kết luận chính.\n\n")

    # ---------------- Axis 1 ----------------
    w("## 1. Trục MISSING — nhóm theo cùng % missing\n\n")
    w("Mỗi feature được snap về anchor gần nhất; biên giữa các tier là trung điểm giữa hai anchor "
      "liền kề nên việc phân nhóm tái lập được khi population dịch nhẹ.\n\n")
    tier_rows = []
    miss = result["missingness"].set_index("missing_tier")
    for t in MISSING_TIERS:
        grp = labels[labels["missing_tier"].astype(str) == t.name]
        m = miss.loc[t.name] if t.name in miss.index else None
        tier_rows.append({
            "tier": t.name,
            "anchor%": t.anchor,
            "feature mẫu": t.exemplar,
            "n_feat": len(grp),
            "missing thực tế": f"{grp['missing_pct'].min():.1f}–{grp['missing_pct'].max():.1f}%" if len(grp) else "",
            "n_block null": int(m["n_missing_blocks"]) if m is not None else 0,
            "structural": "có" if (m is not None and bool(m["structural"])) else ("không" if m is not None else ""),
            "usability": t.usability,
        })
    w(_md(pd.DataFrame(tier_rows), floatfmt="{:.1f}"))
    w("\n**Đọc bảng này thế nào.** Cột `n_block null` là số pattern null *khác nhau* bên trong tier. "
      "Bằng 1 nghĩa là cả tier null trên đúng cùng tập dòng → tier đó là **một nguồn upstream duy nhất**, "
      "và toàn bộ missing của nó được thay thế bởi **một** cờ presence. Lớn hơn 1 nghĩa là tier chỉ "
      "trùng nhau về *tỷ lệ* missing chứ không trùng về *dòng nào* missing — không được impute chung.\n\n")

    for t in MISSING_TIERS:
        info = tier_info(t.name)
        w(f"- **{t.name}** ({info.usability}) — {info.note}\n")
    w("\n")

    # ---------------- Axis 2 ----------------
    w("## 2. Trục SHAPE — nhóm theo dạng phân phối\n\n")
    shape_rows = []
    for shape, grp in labels.groupby("shape", observed=True):
        if grp.empty:
            continue
        shape_rows.append({
            "shape": str(shape),
            "feature mẫu": SHAPE_EXEMPLARS.get(str(shape), "—"),
            "n_feat": len(grp),
            "missing min%": grp["missing_pct"].min(),
            "missing max%": grp["missing_pct"].max(),
            "unique trung vị": grp["n_unique"].median(),
            "trải trên n_tier": int((grp["missing_tier"].value_counts() > 0).sum()),
        })
    w(_md(pd.DataFrame(shape_rows), floatfmt="{:.1f}"))
    w("\nShape được suy ra từ **hai nguồn bằng chứng**: pattern tên và phân phối giá trị thực tế. "
      "Khi hai nguồn mâu thuẫn, giá trị thắng ở nhãn Binary/Technical (đó là tính chất cấu trúc), "
      "tên thắng ở phân biệt Count vs Temporal count (chỉ tên mới mang cửa sổ thời gian).\n\n")
    disagree = labels[~labels["shape_agrees"]]
    if len(disagree):
        w(f"**{len(disagree)}/{n_feat} feature có tên và giá trị không khớp nhau** — cần review vì "
          "đây thường là chỗ tên cột nói dối về nội dung:\n\n")
        w(_md(disagree[["feature", "shape", "shape_evidence", "n_unique", "missing_pct"]],
              floatfmt="{:.1f}", max_rows=20))
        w("\n")

    # ---------------- Axis 3 ----------------
    w("## 3. Trục SEMANTIC — nhóm theo họ nguồn dữ liệu\n\n")
    w("Thứ tự match là **prefix dài trước**: `kqc_` phải test trước `kq_`, `afup_`/`afc_` trước `af_`, "
      "`k_npdl_`/`kg_pdl_` trước `k_` — nếu không prefix ngắn sẽ nuốt prefix dài.\n\n")
    w(_md(result["spread"], floatfmt="{:.1f}"))
    w("\n**`n_tiers_spanned` là cột quan trọng nhất của trục này.** Họ nào nằm gọn trong 1 tier thì đến "
      "từ đúng một bảng và xử lý được như một khối. Họ nào trải trên nhiều tier thực chất là **nhiều "
      "sub-source dùng chung tiền tố tên** — impute hay gắn cờ cho cả họ là sai.\n\n")

    undeclared = sorted({f.name for f in SEMANTIC_FAMILIES if not f.declared}
                        & set(labels["semantic"].astype(str)))
    unassigned = labels[labels["semantic"].astype(str) == "Unassigned"]
    if undeclared or len(unassigned):
        w("### Khoảng trống so với spec ban đầu\n\n")
        if undeclared:
            w("Spec liệt kê 9 họ, nhưng dữ liệu còn các họ sau chưa được khai báo — chúng đang bị bỏ "
              "rơi khỏi mọi quy tắc xử lý theo họ:\n\n")
            for name in undeclared:
                fam = next(f for f in SEMANTIC_FAMILIES if f.name == name)
                cnt = int((labels["semantic"].astype(str) == name).sum())
                w(f"- **{name}** ({cnt} feature) — {fam.note}\n")
            w("\n")
        if len(unassigned):
            w(f"Còn **{len(unassigned)} feature không khớp prefix nào**: "
              f"`{'`, `'.join(unassigned['feature'].head(15))}`\n\n")

    # ---------------- Cross-axis ----------------
    w("## 4. Giao ba trục — kết luận chính\n\n")
    w("### 4.1 Missing tier × Semantic family\n\n")
    w(_crosstab_md(result["crosstabs"]["tier_x_semantic"]))
    w("\n")
    align_ts = result["alignment"]["tier_by_semantic"]
    pure = align_ts[align_ts["purity_pct"] >= 99.9]
    mixed = align_ts[align_ts["purity_pct"] < 99.9]
    w(f"- **{len(pure)}/{len(align_ts)} tier là thuần một họ** → với các tier này, "
      "`missing tier` và `semantic family` là **hai tên gọi của cùng một thứ**, giữ cả hai làm nhóm là thừa.\n")
    if len(mixed):
        w(f"- **{len(mixed)} tier trộn nhiều họ** — đây là các tier mà % missing trùng nhau chỉ do ngẫu nhiên:\n\n")
        w(_md(mixed[["missing_tier", "n_features", "dominant_semantic", "purity_pct", "semantic_mix"]],
              floatfmt="{:.1f}"))
    w("\n")
    multi = result["spread"][result["spread"]["n_tiers_spanned"] > 1]
    if len(multi):
        w("Chiều ngược lại quan trọng hơn: các họ sau **không** gói gọn trong một tier, "
          "nghĩa là % missing bị quyết định bởi **sub-source** chứ không phải bởi họ:\n\n")
        w(_md(multi[["semantic", "n_features", "n_tiers_spanned", "missing_pct_min",
                     "missing_pct_max", "tiers"]], floatfmt="{:.1f}"))
        w("\n> Hệ quả thực hành: quy tắc kiểu \"impute toàn bộ `af_*` bằng 0\" là sai — "
          "các nhánh `af_*` nằm ở những tier rất khác nhau và null của chúng không xảy ra trên cùng tập dòng.\n\n")

    w("### 4.2 Missing tier × Shape\n\n")
    w(_crosstab_md(result["crosstabs"]["tier_x_shape"]))
    w("\n")
    w("### 4.3 Semantic × Shape\n\n")
    w(_crosstab_md(result["crosstabs"]["semantic_x_shape"]))
    w("\n")

    # ---------------- Redundancy ----------------
    w("## 5. Trùng lặp trong nhóm\n\n")
    comp_rows = []
    for axis, results in result["groups"].items():
        for gr in results:
            s = gr.summary
            if s["n_features"] < 2:
                continue
            comp_rows.append({
                "trục": axis, "nhóm": s["group"], "n_feat": s["n_features"],
                "n_cụm": s["n_redundancy_clusters"], "giữ lại": s["n_representatives"],
                "giảm %": s["compression_pct"],
            })
    comp = pd.DataFrame(comp_rows).sort_values("giảm %", ascending=False)
    w(_md(comp, floatfmt="{:.0f}", max_rows=25))
    w("\nTương quan chỉ được tính trên các dòng **cả hai feature cùng có mặt**. Nếu tính trên toàn bộ "
      "dòng, việc hai feature cùng null sẽ giả dạng thành tương quan cao và toàn bộ bảng này sẽ vô nghĩa.\n\n")

    # The compression table says how much can go; this says exactly which pairs.
    pairs = []
    for axis, results in result["groups"].items():
        if axis != "semantic":  # one axis is enough - pairs repeat across axes
            continue
        for gr in results:
            if gr.association.empty:
                continue
            top = gr.association.dropna(subset=["assoc"]).nlargest(3, "assoc")
            for row in top.itertuples(index=False):
                pairs.append({"họ": gr.group, "feature A": row.feature_a, "feature B": row.feature_b,
                              "phương pháp": row.method, "liên hệ": row.assoc, "n chung": row.n_overlap})
    if pairs:
        w("**Các cặp trùng lặp mạnh nhất trong từng họ** (top 3 mỗi họ) — đây là danh sách cụ thể để "
          "quyết định bỏ feature nào:\n\n")
        pairs_df = pd.DataFrame(pairs).sort_values("liên hệ", ascending=False)
        w(_md(pairs_df, floatfmt="{:.3f}", max_rows=25))
        w("\nCác cửa sổ thời gian lồng nhau (`*_30d` ⊂ `*_90d` ⊂ `*_365d`) là nguồn trùng lặp lớn nhất "
          "và cũng dễ xử lý nhất: giữ cửa sổ dài nhất làm mức nền, và thay các cửa sổ ngắn bằng **tỷ lệ** "
          "so với nó (`n_30d / n_365d`) — tỷ lệ mang thông tin về xu hướng gần đây mà mức tuyệt đối không có.\n\n")

    # ---------------- IV ----------------
    if result.get("iv") is not None and not result["iv"].empty:
        iv = result["iv"]
        w("## 6. Missing có phải là tín hiệu không? (phân rã IV)\n\n")
        w("IV của mỗi feature được tách làm hai phần: `iv_presence` — IV của chính cờ nhị phân "
          "*có bản ghi hay không* (tính cả hai phía của phép chia), và `iv_value` — phần đến từ "
          "**giá trị**, tính riêng trên các dòng có mặt.\n\n")
        w("**Top 20 theo IV tổng:**\n\n")
        w(_md(iv.head(20)[["feature", "iv_total", "iv_presence", "iv_value",
                           "presence_share_of_iv", "n_obs", "strength"]], floatfmt="{:.4f}"))
        flag_only = iv[(iv["presence_share_of_iv"] > 70) & (iv["iv_total"] > 0.02)]
        w(f"\n**{len(flag_only)} feature có trên 70% IV đến từ presence** — với những feature này, "
          "giá trị gần như không thêm gì so với một cờ nhị phân. Thay chúng bằng cờ presence "
          "vừa giữ nguyên sức phân biệt vừa loại bỏ toàn bộ vấn đề impute:\n\n")
        if len(flag_only):
            w(_md(flag_only[["feature", "iv_total", "iv_presence", "iv_value", "presence_share_of_iv", "missing_woe"]],
                  floatfmt="{:.4f}", max_rows=20))
        w("\n**IV trung vị theo tier** — cho thấy sparse không đồng nghĩa với vô dụng. "
          "`value_iv_median` để trống khi không feature nào trong tier đủ số dòng quan sát "
          "để IV theo giá trị có ý nghĩa:\n\n")
        joined = labels.merge(iv, on="feature", how="left")
        by_tier = (joined.groupby("missing_tier", observed=True)
                   .agg(n_feat=("feature", "size"), iv_median=("iv_total", "median"),
                        iv_max=("iv_total", "max"), value_iv_median=("iv_value", "median"),
                        n_value_iv_reliable=("iv_value_reliable", "sum"),
                        presence_share_median=("presence_share_of_iv", "median"))
                   .reset_index())
        # An iv_value computed on a few hundred observed rows is noise, not
        # signal; blank it rather than let it be read as a real number.
        by_tier.loc[by_tier["n_value_iv_reliable"] == 0, "value_iv_median"] = float("nan")
        by_tier["missing_tier"] = by_tier["missing_tier"].astype(str)
        w(_md(by_tier[by_tier["n_feat"] > 0], floatfmt="{:.4f}"))
        w("\n")

    # ---------------- Quality ----------------
    q = result["quality"]
    w("## 7. Feature cần loại hoặc review\n\n")
    if q.empty:
        w("_Không phát hiện vấn đề chất lượng._\n\n")
    else:
        w(_md(q, max_rows=40))
        w("\n")

    # ---------------- Actions ----------------
    w("## 8. Chiến lược xử lý theo nhóm\n\n")
    for axis, title in (("missing_tier", "Theo tier missing"),
                        ("shape", "Theo shape"),
                        ("semantic", "Theo họ semantic")):
        w(f"### {title}\n\n")
        for gr in sorted(result["groups"][axis], key=lambda g: -g.summary["n_features"]):
            if not gr.recommendation["actions"]:
                continue
            w(f"**{gr.group}** ({gr.summary['n_features']} feature)\n\n")
            for a in gr.recommendation["actions"]:
                w(f"- {a}\n")
            w("\n")

    text = buf.getvalue()
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return text
