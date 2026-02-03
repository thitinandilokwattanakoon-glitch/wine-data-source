import streamlit as st
import pandas as pd
import numpy as np
import os
import io
import requests

# =========================================================
# Page Config (ต้องอยู่ก่อน st อื่น ๆ)
# =========================================================
st.set_page_config(page_title="Wine Dashboard (Before vs After)", layout="wide")

# =========================================================
# Helpers: robust CSV loader
# =========================================================
def safe_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")

def try_read_csv(content: bytes) -> pd.DataFrame:
    # พยายามอ่านแบบ utf-8 ก่อน ถ้าไม่ได้ค่อย fallback
    try:
        return pd.read_csv(io.BytesIO(content))
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(content), encoding="latin1")

def fetch_drive_csv(file_id: str) -> pd.DataFrame:
    """
    อ่านไฟล์จาก Google Drive โดยไม่ใช้ gdown
    เงื่อนไข: ไฟล์ต้องแชร์เป็น 'Anyone with the link'
    """
    # แบบ direct download
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    r = requests.get(url, timeout=60)

    # บางครั้ง Drive จะส่งหน้า confirm/virus scan (HTML) มาแทน
    # ให้ลองหา confirm token แล้วยิงซ้ำ
    if "text/html" in r.headers.get("Content-Type", "") and b"confirm=" in r.content:
        text = r.text
        token = None
        # หา confirm=... ใน HTML แบบง่าย ๆ
        import re
        m = re.search(r"confirm=([0-9A-Za-z_]+)", text)
        if m:
            token = m.group(1)
        if token:
            url2 = f"https://drive.google.com/uc?export=download&confirm={token}&id={file_id}"
            r = requests.get(url2, timeout=60)

    # ถ้ายังเป็น HTML อยู่ แปลว่า permission มีปัญหา
    ctype = r.headers.get("Content-Type", "")
    if "text/html" in ctype and (b"<html" in r.content[:2000].lower()):
        raise ValueError(
            "Google Drive ส่งกลับมาเป็นหน้า HTML (น่าจะยังไม่ public หรือโดนจำกัดการดาวน์โหลด) "
            "ให้ตั้งแชร์ไฟล์เป็น 'Anyone with the link' หรือใช้วิธี Upload file แทน"
        )

    return try_read_csv(r.content)

@st.cache_data(show_spinner=False)
def load_csv_from_upload(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)

@st.cache_data(show_spinner=False)
def load_csv_from_local(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

@st.cache_data(show_spinner=False)
def load_csv_from_drive(file_id: str) -> pd.DataFrame:
    return fetch_drive_csv(file_id)

# =========================================================
# Data Quality Metrics (Before/After + Compare)
# =========================================================
def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    cnt = df.isnull().sum()
    pct = (df.isnull().mean() * 100).round(2)
    return pd.DataFrame({"Missing Count": cnt, "Missing (%)": pct})

def invalid_format_counts(df: pd.DataFrame) -> pd.Series:
    """
    Invalid format ที่ตรวจได้จริง (ปรับให้เข้ากับชุดไวน์):
    - price: <= 0 (ไม่รวม NaN)
    - points: < 80 หรือ > 100 (ช่วงคะแนนรีวิวไวน์ทั่วไป)
    - text: ว่าง/ช่องว่างล้วน
    """
    invalid = pd.Series(0, index=df.columns, dtype="int64")

    if "price" in df.columns:
        price = safe_numeric(df["price"])
        invalid["price"] = int(((price.notna()) & (price <= 0)).sum())

    if "points" in df.columns:
        pts = safe_numeric(df["points"])
        invalid["points"] = int(((pts < 80) | (pts > 100)).sum())

    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for c in text_cols:
        s = df[c].dropna().astype(str)
        invalid[c] = int((s.str.strip() == "").sum())

    return invalid

def inconsistent_space_counts(df: pd.DataFrame) -> pd.Series:
    """Inconsistent: มีช่องว่างหน้าหลังในฟิลด์ข้อความ"""
    inc = pd.Series(0, index=df.columns, dtype="int64")
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for c in text_cols:
        s = df[c].dropna().astype(str)
        inc[c] = int(s.str.contains(r"^\s|\s$", regex=True).sum())
    return inc

def case_issue_counts(df: pd.DataFrame) -> pd.Series:
    """Case issue: จำนวน unique เดิม - unique หลัง lower()"""
    case = pd.Series(0, index=df.columns, dtype="int64")
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for c in text_cols:
        s = df[c].dropna().astype(str)
        case[c] = int(s.nunique() - s.str.lower().nunique())
    return case

def duplicate_counts(df: pd.DataFrame) -> dict:
    out = {"Full-row duplicates": int(df.duplicated().sum())}
    key_cols = [c for c in ["title", "winery", "variety"] if c in df.columns]
    out["Key duplicates (title+winery+variety)"] = (
        int(df.duplicated(subset=key_cols).sum()) if len(key_cols) == 3 else np.nan
    )
    return out

def quality_table(df: pd.DataFrame) -> pd.DataFrame:
    miss = missing_table(df)
    invalid = invalid_format_counts(df)
    inc = inconsistent_space_counts(df)
    case = case_issue_counts(df)
    return pd.DataFrame({
        "Missing Count": miss["Missing Count"],
        "Missing (%)": miss["Missing (%)"],
        "Invalid Format": invalid,
        "Inconsistent (Spaces)": inc,
        "Case Issue": case
    })

def kpi_summary(df: pd.DataFrame) -> dict:
    q = quality_table(df)
    dup = duplicate_counts(df)
    return {
        "rows": len(df),
        "cols": df.shape[1],
        "total_missing": int(df.isnull().sum().sum()),
        "missing_cols": int((q["Missing Count"] > 0).sum()),
        "invalid_cols": int((q["Invalid Format"] > 0).sum()),
        "inconsistent_cols": int((q["Inconsistent (Spaces)"] > 0).sum()),
        "case_cols": int((q["Case Issue"] > 0).sum()),
        "dup_full": int(dup["Full-row duplicates"]),
        "dup_key": dup["Key duplicates (title+winery+variety)"],
    }

def compare_kpi(before: dict, after: dict) -> pd.DataFrame:
    rows = []
    for k in ["rows","cols","total_missing","missing_cols","invalid_cols","inconsistent_cols","case_cols","dup_full","dup_key"]:
        b = before.get(k, np.nan)
        a = after.get(k, np.nan)
        # delta: before - after (ยิ่งบวกมาก ยิ่งดีสำหรับปัญหาคุณภาพข้อมูล)
        if isinstance(b, float) and np.isnan(b): 
            d = np.nan
        elif isinstance(a, float) and np.isnan(a):
            d = np.nan
        else:
            d = b - a
        rows.append([k, b, a, d])
    return pd.DataFrame(rows, columns=["Metric", "Before", "After", "Before-After (Delta)"])

def bar_section(df_metrics: pd.DataFrame, col: str, title: str, show_zero: bool):
    st.subheader(title)
    data = df_metrics[[col]].copy()
    if not show_zero:
        data = data[data[col] > 0]
    if data.empty:
        st.info("ไม่พบค่า > 0")
        return
    st.bar_chart(data[col])

# =========================================================
# Sidebar: Data Source + Before/After selector
# =========================================================
st.sidebar.title("เมนู (Menu)")

page = st.sidebar.radio(
    "เลือกหน้า (Page)",
    [
        "1) Overview (Before/After)",
        "2) Data Quality (Audit)",
        "3) EDA",
        "4) Insights (ที่จำไว้)",
        "5) Compare Before vs After"
    ]
)

st.sidebar.divider()

source_mode = st.sidebar.radio(
    "วิธีโหลดข้อมูล (Data Loading)",
    ["Upload files (แนะนำ/ชัวร์สุด)", "Local files", "Google Drive File IDs"]
)

show_zero_bars = st.sidebar.checkbox("แสดงคอลัมน์ที่ค่าเป็น 0 ในกราฟ (Show zeros)", value=False)

st.sidebar.divider()
st.sidebar.subheader("เลือกชุดข้อมูลที่จะแสดงในหน้า 1–4")
dataset_view = st.sidebar.radio("Dataset", ["Before (RAW)", "After (CLEAN)"])

# =========================================================
# Load Before & After
# =========================================================
before_df = None
after_df = None

try:
    if source_mode.startswith("Upload"):
        st.sidebar.caption("อัปโหลดไฟล์ CSV ทั้ง Before และ After")
        up_before = st.sidebar.file_uploader("Upload BEFORE (RAW).csv", type=["csv"], key="up_before")
        up_after  = st.sidebar.file_uploader("Upload AFTER (CLEAN).csv", type=["csv"], key="up_after")

        if up_before is None or up_after is None:
            st.info("กรุณาอัปโหลดไฟล์ Before และ After ทาง Sidebar ให้ครบก่อน")
            st.stop()

        with st.spinner("กำลังโหลดไฟล์ (Upload)..."):
            before_df = load_csv_from_upload(up_before)
            after_df  = load_csv_from_upload(up_after)

        st.sidebar.success("โหลดไฟล์จาก Upload สำเร็จ ✅")

    elif source_mode.startswith("Local"):
        st.sidebar.caption("ใส่ชื่อไฟล์ (ต้องอยู่โฟลเดอร์เดียวกับ app.py)")
        default_before = "wine_before.csv"
        default_after  = "wine_after.csv"
        before_path = st.sidebar.text_input("BEFORE filename", value=default_before)
        after_path  = st.sidebar.text_input("AFTER filename", value=default_after)

        with st.spinner("กำลังโหลดไฟล์ (Local)..."):
            before_df = load_csv_from_local(before_path)
            after_df  = load_csv_from_local(after_path)

        st.sidebar.success("โหลดไฟล์จาก Local สำเร็จ ✅")

    else:
        st.sidebar.caption("ใส่ Google Drive File ID (ไฟล์ต้องเป็น Anyone with the link)")
        before_id = st.sidebar.text_input("BEFORE File ID", value="1HW6AUR0X5XxkcWqblWD1dZKQSgtMwyK0")
        after_id  = st.sidebar.text_input("AFTER File ID",  value="1Jsv9UEeAfQ8EiBXYFe0eyJnkbwdNPsbI")

        with st.spinner("กำลังโหลดไฟล์ (Google Drive)..."):
            before_df = load_csv_from_drive(before_id.strip())
            after_df  = load_csv_from_drive(after_id.strip())

        st.sidebar.success("โหลดจาก Google Drive สำเร็จ ✅")

except FileNotFoundError as e:
    st.error(f"ไม่พบไฟล์ Local: {e}")
    st.stop()
except Exception as e:
    st.error(f"โหลดข้อมูลไม่สำเร็จ: {e}")
    st.stop()

# ชุดข้อมูลที่ใช้แสดงในหน้า 1–4
df = before_df if dataset_view.startswith("Before") else after_df

# =========================================================
# Page 1: Overview
# =========================================================
if page.startswith("1)"):
    st.title("📌 Overview (Before/After)")
    st.caption("หน้า Overview ต้องพาผู้ใช้เห็นภาพรวมเร็ว และกดไปดูรายละเอียดได้ (Overview → Detail)")

    kpi = kpi_summary(df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{kpi['rows']:,}")
    c2.metric("Features", f"{kpi['cols']:,}")
    c3.metric("Total missing", f"{kpi['total_missing']:,}")
    c4.metric("Full-row duplicates", f"{kpi['dup_full']:,}")

    st.markdown("---")
    st.subheader("Data Quality Quick Summary")
    st.write(
        f"- Missing features: **{kpi['missing_cols']}**\n"
        f"- Invalid format features: **{kpi['invalid_cols']}**\n"
        f"- Inconsistent (spaces) features: **{kpi['inconsistent_cols']}**\n"
        f"- Case issue features: **{kpi['case_cols']}**"
    )

    st.subheader("Preview")
    st.dataframe(df.head(30))

# =========================================================
# Page 2: Data Quality (Audit)
# =========================================================
elif page.startswith("2)"):
    st.title("✅ Data Quality (Audit)")
    q = quality_table(df)

    st.subheader("Per-feature Quality Table")
    st.dataframe(q)

    st.markdown("---")
    colA, colB = st.columns(2)
    with colA:
        bar_section(q, "Missing Count", "Missing Count by Feature", show_zero_bars)
    with colB:
        bar_section(q, "Missing (%)", "Missing (%) by Feature", show_zero_bars)

    st.markdown("---")
    colC, colD = st.columns(2)
    with colC:
        bar_section(q, "Invalid Format", "Invalid Format by Feature", show_zero_bars)
    with colD:
        bar_section(q, "Inconsistent (Spaces)", "Leading/Trailing Spaces by Feature", show_zero_bars)

    st.markdown("---")
    bar_section(q, "Case Issue", "Case Issue by Feature", show_zero_bars)

    st.markdown("---")
    st.subheader("Duplicates")
    dup = duplicate_counts(df)
    d1, d2 = st.columns(2)
    d1.metric("Full-row duplicates", f"{dup['Full-row duplicates']:,}")
    if not (isinstance(dup["Key duplicates (title+winery+variety)"], float) and np.isnan(dup["Key duplicates (title+winery+variety)"])):
        d2.metric("Key dup (title+winery+variety)", f"{int(dup['Key duplicates (title+winery+variety)']):,}")
    else:
        d2.metric("Key dup (title+winery+variety)", "N/A")

# =========================================================
# Page 3: EDA
# =========================================================
elif page.startswith("3)"):
    st.title("📊 EDA")
    st.sidebar.divider()
    st.sidebar.subheader("Filters")

    df_f = df.copy()

    if "country" in df_f.columns:
        countries = ["All"] + sorted([c for c in df_f["country"].dropna().unique()])
        sel_country = st.sidebar.selectbox("Country", countries)
        if sel_country != "All":
            df_f = df_f[df_f["country"] == sel_country]

    # price range
    if "price" in df_f.columns:
        price_num = safe_numeric(df_f["price"]).dropna()
        if len(price_num) > 0:
            pmin, pmax = float(price_num.min()), float(price_num.max())
            r = st.sidebar.slider("Price range", min_value=pmin, max_value=pmax, value=(pmin, pmax))
            df_f = df_f[(safe_numeric(df_f["price"]) >= r[0]) & (safe_numeric(df_f["price"]) <= r[1])]

    # points range
    if "points" in df_f.columns:
        pts_num = safe_numeric(df_f["points"]).dropna()
        if len(pts_num) > 0:
            ptmin, ptmax = int(pts_num.min()), int(pts_num.max())
            r2 = st.sidebar.slider("Points range", min_value=ptmin, max_value=ptmax, value=(ptmin, ptmax))
            df_f = df_f[(safe_numeric(df_f["points"]) >= r2[0]) & (safe_numeric(df_f["points"]) <= r2[1])]

    st.subheader("Descriptive Statistics")
    num_cols = [c for c in ["price", "points"] if c in df_f.columns]
    if num_cols:
        tmp = df_f[num_cols].copy()
        for c in num_cols:
            tmp[c] = safe_numeric(tmp[c])
        st.dataframe(tmp.describe().T)
    else:
        st.info("ไม่พบคอลัมน์ price/points")

    st.markdown("---")
    st.subheader("Distribution")

    if "points" in df_f.columns:
        pts = safe_numeric(df_f["points"]).dropna().astype(int)
        st.write("Points distribution")
        st.bar_chart(pts.value_counts().sort_index())

    if "price" in df_f.columns:
        price = safe_numeric(df_f["price"]).dropna()
        bins = st.slider("Price bins", 5, 50, 20)
        price_bins = pd.cut(price, bins=bins)
        price_counts = price_bins.value_counts().sort_index()
        price_counts.index = price_counts.index.astype(str)  # altair safe
        st.write("Price distribution (binned)")
        st.bar_chart(price_counts)

    st.markdown("---")
    st.subheader("Relationship: Price vs Points")
    if "price" in df_f.columns and "points" in df_f.columns:
        tmp = df_f[["price", "points"]].copy()
        tmp["price"] = safe_numeric(tmp["price"])
        tmp["points"] = safe_numeric(tmp["points"])
        tmp = tmp.dropna()
        if len(tmp) > 0:
            corr = tmp["price"].corr(tmp["points"])
            st.metric("Pearson correlation", f"{corr:.3f}")
            st.scatter_chart(tmp.sample(min(3000, len(tmp))), x="price", y="points")
        else:
            st.info("ข้อมูลไม่พอหลังกรอง")
    else:
        st.info("ต้องมี price และ points")

    st.markdown("---")
    st.subheader("Filtered preview")
    st.dataframe(df_f.head(50))

# =========================================================
# Page 4: Insights (ที่จำไว้)
# =========================================================
elif page.startswith("4)"):
    st.title("💡 Insights (ที่จำไว้) + หลักฐานจากข้อมูลจริง")
    st.caption("ทุก Insight ต้องมีตัวเลข/กราฟยืนยัน และพูดแบบ What → Why → So What")

    df_i = df.copy()
    if "price" in df_i.columns:
        df_i["price"] = safe_numeric(df_i["price"])
    if "points" in df_i.columns:
        df_i["points"] = safe_numeric(df_i["points"])

    # Insight 1
    st.subheader("Insight 1: ราคาไวน์สูง ≠ คะแนนสูงเสมอไป")
    if "price" in df_i.columns and "points" in df_i.columns:
        tmp = df_i[["price", "points"]].dropna()
        if len(tmp) > 0:
            corr = tmp["price"].corr(tmp["points"])
            st.write(f"**What:** ความสัมพันธ์ price กับ points = **{corr:.3f}** (ยิ่งใกล้ 0 ยิ่งสัมพันธ์น้อย)")
            st.write("**Why:** คะแนนสะท้อนรสชาติ/คุณภาพจากผู้รีวิวมากกว่าราคา และราคากระจายกว้าง (มีไวน์แพงมากจำนวนน้อย)")
            st.write("**So What:** แนะนำผู้ใช้หาความคุ้มค่าได้ ไม่จำเป็นต้องเลือกไวน์แพงเสมอ")
            st.scatter_chart(tmp.sample(min(3000, len(tmp))), x="price", y="points")
        else:
            st.info("ไม่มีข้อมูลพอสำหรับคำนวณ")
    else:
        st.info("ต้องมีคอลัมน์ price และ points")

    st.markdown("---")

    # Insight 2
    st.subheader("Insight 2: คะแนนไวน์ส่วนใหญ่อยู่ช่วงกลาง–สูง (Reviewer bias)")
    if "points" in df_i.columns:
        pts = df_i["points"].dropna().astype(int)
        if len(pts) > 0:
            p05, p95 = np.percentile(pts, [5, 95])
            st.write(f"**What:** 5%–95% ของคะแนนอยู่ช่วงประมาณ **{int(p05)}–{int(p95)}**")
            st.write("**Why:** คะแนนมี bias เพราะไวน์คุณภาพต่ำมากมักไม่ถูกรีวิว หรือไม่ค่อยถูกนำเสนอในชุดข้อมูล")
            st.write("**So What:** ถ้าจะจัดอันดับ/แนะนำ อย่าใช้คะแนนอย่างเดียว ควรใช้ราคา ประเทศ ชนิดองุ่นร่วม")
            st.bar_chart(pts.value_counts().sort_index())
        else:
            st.info("ไม่พบคะแนน")
    else:
        st.info("ไม่พบคอลัมน์ points")

    st.markdown("---")

    # Insight 3
    st.subheader("Insight 3: ประเทศผู้ผลิตมีผลต่อความคุ้มค่า (Value-for-Money)")
    if all(c in df_i.columns for c in ["country", "price", "points"]):
        tmp = df_i[["country", "price", "points"]].dropna()
        if len(tmp) > 0:
            min_n = st.slider("min reviews per country", 50, 1000, 200)
            g = tmp.groupby("country").agg(
                n=("points", "count"),
                avg_points=("points", "mean"),
                med_price=("price", "median")
            )
            g = g[g["n"] >= min_n].copy()
            if len(g) > 0:
                g["value_score"] = g["avg_points"] / g["med_price"]
                top = g.sort_values("value_score", ascending=False).head(10)
                st.write("**What:** ประเทศที่คะแนนเฉลี่ยดี แต่ราคา median ไม่สูง → value_score สูง")
                st.write("**Why:** โครงสร้างตลาด/แบรนด์/สัดส่วนไวน์พรีเมียมของแต่ละประเทศต่างกัน")
                st.write("**So What:** ทำฟีเจอร์แนะนำไวน์ตามงบ (budget-based recommendation) ได้")
                st.dataframe(top[["n", "avg_points", "med_price", "value_score"]])
                st.bar_chart(top["value_score"])
            else:
                st.info("หลังตั้ง threshold แล้ว ไม่มีประเทศพอ")
        else:
            st.info("ข้อมูลไม่พอ")
    else:
        st.info("ต้องมี country, price, points")

    st.markdown("---")

    # Insight 4
    st.subheader("Insight 4: ชนิดองุ่นบางประเภทได้คะแนนสูงและสม่ำเสมอ")
    if all(c in df_i.columns for c in ["variety", "points"]):
        tmp = df_i[["variety", "points"]].dropna()
        min_n2 = st.slider("min reviews per variety", 50, 2000, 300)
        g = tmp.groupby("variety").agg(
            n=("points", "count"),
            avg_points=("points", "mean"),
            std_points=("points", "std")
        )
        g = g[g["n"] >= min_n2].copy()
        if len(g) > 0:
            top_high = g.sort_values("avg_points", ascending=False).head(10)
            top_consistent = g.sort_values(["std_points", "avg_points"], ascending=[True, False]).head(10)

            st.write("**What:** มีทั้งกลุ่ม 'คะแนนเฉลี่ยสูง' และกลุ่ม 'สม่ำเสมอ (std ต่ำ)'")
            st.write("**Why:** บางสายพันธุ์เป็นมาตรฐานตลาด/คุณภาพการผลิตนิ่ง ผู้รีวิวคุ้นเคย")
            st.write("**So What:** ใช้ variety เป็นฟีเจอร์หลักในการจัดอันดับ/แนะนำ หรือทำโมเดลทำนายคะแนน")

            c1, c2 = st.columns(2)
            with c1:
                st.write("Top 10: High avg points")
                st.dataframe(top_high[["n", "avg_points", "std_points"]])
            with c2:
                st.write("Top 10: Most consistent (low std + high avg)")
                st.dataframe(top_consistent[["n", "avg_points", "std_points"]])
        else:
            st.info("หลัง threshold แล้ว variety ไม่พอ")
    else:
        st.info("ต้องมี variety และ points")

# =========================================================
# Page 5: Compare Before vs After
# =========================================================
else:
    st.title("🆚 Compare Before vs After (ตามเกณฑ์)")
    st.caption("หน้านี้คือหลักฐาน Before–After สำหรับคะแนนเรื่อง Data Quality + ความโปร่งใส")

    before_kpi = kpi_summary(before_df)
    after_kpi = kpi_summary(after_df)

    st.subheader("KPI Comparison (Before vs After)")
    comp = compare_kpi(before_kpi, after_kpi)
    st.dataframe(comp)

    st.markdown("---")
    st.subheader("Quality Table Comparison (Top problem columns)")
    q_before = quality_table(before_df)
    q_after  = quality_table(after_df)

    # รวมเฉพาะคอลัมน์ที่มีปัญหาใน before
    problem_cols = q_before[(q_before["Missing Count"] > 0) |
                            (q_before["Invalid Format"] > 0) |
                            (q_before["Inconsistent (Spaces)"] > 0) |
                            (q_before["Case Issue"] > 0)].index.tolist()

    if len(problem_cols) == 0:
        st.info("Before ไม่พบปัญหาตามนิยามที่ตั้งไว้")
    else:
        show_n = st.slider("จำนวนคอลัมน์ปัญหาที่จะแสดง", 5, min(50, len(problem_cols)), min(15, len(problem_cols)))
        cols_show = problem_cols[:show_n]

        left, right = st.columns(2)
        with left:
            st.write("Before (RAW) - problem columns")
            st.dataframe(q_before.loc[cols_show])
        with right:
            st.write("After (CLEAN) - same columns")
            # ถ้า after ไม่มีคอลัมน์บางตัว ให้ align
            exist_cols = [c for c in cols_show if c in q_after.index]
            st.dataframe(q_after.loc[exist_cols])

    st.markdown("---")
    st.subheader("Quick Conclusion")
    st.write(
        "- ถ้า Delta (Before-After) ของ Missing/Invalid/Inconsistent/Case/Duplicates เป็นบวกเยอะ → แปลว่าทำความสะอาดแล้วดีขึ้น\n"
        "- ให้ใช้หน้านี้เป็นหลักฐานประกอบสไลด์/การตอบกรรมการ (อธิบายว่าทำอะไรไปบ้าง และผลกระทบต่อสถิติเป็นอย่างไร)"
    )
