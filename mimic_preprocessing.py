import os
import numpy as np
import pandas as pd
from zipfile import ZipFile
from dateutil.relativedelta import relativedelta
import re
import gzip


def _flatten_cols_keep(df: pd.DataFrame, prefix: str, keep: list) -> pd.DataFrame:
    
    new_cols = []
    for c in df.columns:
        if c in keep:
            new_cols.append(c)
        else:
            if isinstance(c, tuple):
                stat, item = c
                new_cols.append(f"{prefix}_{stat}_{item}")
            else:
                new_cols.append(f"{prefix}_{c}")
    df.columns = new_cols
    return df

def build_lab_features(le: pd.DataFrame, group_cols: list, stats=("mean","std")) -> pd.DataFrame:
    
    if le.empty:
        return pd.DataFrame(columns=group_cols)

    le = le.copy()
    le.columns = [str(c).strip() for c in le.columns]
    if "CHARTTIME" in le.columns:
        le["CHARTTIME"] = pd.to_datetime(le["CHARTTIME"], errors="coerce")

    agg = (
        le.sort_values(group_cols + ["ITEMID", "CHARTTIME"])
          .groupby(group_cols + ["ITEMID"])["VALUENUM"]
          .agg(list(stats))
          .reset_index()
    )

    wide = agg.pivot_table(index=group_cols, columns="ITEMID", values=list(stats))

    wide.columns = [f"lab_{lvl0}_{int(lvl1)}" for (lvl0, lvl1) in wide.columns.to_flat_index()]
    wide = wide.reset_index()

    for col in group_cols:
        if col not in wide.columns:
            wide[col] = pd.NA

    wide = wide[group_cols + [c for c in wide.columns if c not in group_cols]]
    return wide


def build_chart_features(ce: pd.DataFrame, group_cols: list, stats=("mean","std")) -> pd.DataFrame:
    
    if ce.empty:
        return pd.DataFrame(columns=group_cols)

    ce = ce.copy()
    ce.columns = [str(c).strip() for c in ce.columns]
    if "CHARTTIME" in ce.columns:
        ce["CHARTTIME"] = pd.to_datetime(ce["CHARTTIME"], errors="coerce")

    agg = (
        ce.sort_values(group_cols + ["ITEMID", "CHARTTIME"])
          .groupby(group_cols + ["ITEMID"])["VALUENUM"]
          .agg(list(stats))
          .reset_index()
    )

    wide = agg.pivot_table(index=group_cols, columns="ITEMID",
                           values=list(stats))
    wide.columns = [f"vital_{lvl0}_{int(lvl1)}" for (lvl0, lvl1) in wide.columns.to_flat_index()]
    wide = wide.reset_index()

    for col in group_cols:
        if col not in wide.columns:
            wide[col] = pd.NA

    wide = wide[group_cols + [c for c in wide.columns if c not in group_cols]]
    return wide

# ---------- helpers: windows ----------
def window_admission(df, admissions, time_col):
    tmp = df.merge(admissions[["SUBJECT_ID","HADM_ID","ADMITTIME","DISCHTIME"]],
                   on=["SUBJECT_ID","HADM_ID"], how="inner")
    t = pd.to_datetime(tmp[time_col])
    return tmp[(t >= tmp["ADMITTIME"]) & (t <= tmp["DISCHTIME"])].copy()

def window_icustay_full(df, icustays, time_col):
    tmp = df.merge(icustays[["ICUSTAY_ID","INTIME","OUTTIME"]],
                   on="ICUSTAY_ID", how="inner")
    t = pd.to_datetime(tmp[time_col])
    return tmp[(t >= tmp["INTIME"]) & (t <= tmp["OUTTIME"])].copy()

def window_icustay_first24(df, icustays, time_col):
    tmp = df.merge(icustays[["ICUSTAY_ID","INTIME"]],
                   on="ICUSTAY_ID", how="inner")
    t = pd.to_datetime(tmp[time_col])
    return tmp[(t >= tmp["INTIME"]) & (t <= tmp["INTIME"] + pd.Timedelta(hours=24))].copy()

def window_until_creatinine_time(events, creat_last_times, time_col):
    
    tmp = events.merge(creat_last_times, on=["SUBJECT_ID","HADM_ID"], how="inner")
    t = pd.to_datetime(tmp[time_col])
    return tmp[(t >= tmp["ADMITTIME"]) & (t <= tmp["CREAT_LAST_TIME"])].copy()

# ---------- labels helpers ----------
def safe_diff_years(row):
    try:
        return relativedelta(row['ADMITTIME'], row['DOB']).years
    except Exception:
        return pd.NA

# ---------- TASK BUILDER ----------

def drop_itemid_features(df: pd.DataFrame, itemids: set, prefixes=("lab","vital")) -> pd.DataFrame:
    
    if df.empty or not itemids:
        return df
    cols_to_drop = []
    for c in df.columns:
        if isinstance(c, str) and any(c.startswith(p+"_") for p in prefixes):
            m = re.search(r"_(\d+)$", c)
            if m and int(m.group(1)) in itemids:
                cols_to_drop.append(c)
    return df.drop(columns=cols_to_drop, errors="ignore")

def drop_exact(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    
    return df.drop(columns=[c for c in cols if c in df.columns], errors="ignore")

def drop_comorb_by_prefix(df: pd.DataFrame, prefixes: set) -> pd.DataFrame:
    
    to_drop = [p for p in prefixes if p in df.columns]
    return df.drop(columns=to_drop, errors="ignore")

def make_task_matrices(patients, admissions, diagnoses, icustays, labevents, chartevents):
    # ---------------- DEMO & COMORB ----------------
    demo = patients.merge(admissions, on="SUBJECT_ID")
    def safe_diff_years(row):
        try:
            return relativedelta(row['ADMITTIME'], row['DOB']).years
        except Exception:
            return pd.NA
    demo["AGE"] = demo.apply(safe_diff_years, axis=1)
    demo.loc[demo['AGE'] > 100, 'AGE'] = 90
    demo = demo[demo.AGE > 14]
    demo["GENDER"] = demo["GENDER"].map({"M":1, "F":0})

    def encode_as_int_preserving_nan(df: pd.DataFrame, cols):
        
        df = df.copy()
        encoders = {}

        for c in cols:
            s = df[c]
            mask = s.notna()

            s_norm = s.copy()
            s_norm.loc[mask] = s.loc[mask].astype(str).str.strip().str.upper()

            cats = pd.Series(s_norm.loc[mask].unique()).sort_values(kind="stable")
            enc = {cat: i for i, cat in enumerate(cats)}
            encoders[c] = enc

            df[c] = s_norm.map(enc).astype("float32")

        return df, encoders

    cat_cols = demo[[ "MARITAL_STATUS", "ETHNICITY"]].columns.tolist()
    df_enc, maps = encode_as_int_preserving_nan(demo, cat_cols)

    demo=[]
    demo = df_enc[["SUBJECT_ID","HADM_ID","AGE","GENDER", "MARITAL_STATUS", "ETHNICITY"]].drop_duplicates()

    diagnoses = diagnoses.copy()
    diagnoses["prefix"] = diagnoses["ICD9_CODE"].astype(str).str[:3]
    comorb_flags = (
        diagnoses.groupby(["SUBJECT_ID","HADM_ID"])["prefix"]
                 .value_counts().unstack(fill_value=0)
                 .clip(upper=1).reset_index()
    )
    base_hadm = demo.merge(comorb_flags, on=["SUBJECT_ID","HADM_ID"], how="left")


    # ===================== Task 1: ICU LOS severity =====================
    y3 = icustays[["SUBJECT_ID","HADM_ID","ICUSTAY_ID","LOS"]].dropna().copy()
    y3["Y_task3_ICU_severity"] = pd.cut(y3["LOS"], bins=[-np.inf,1,3,5,np.inf], labels=[0,1,2,3]).astype(int)

    ce3 = window_icustay_full(
        chartevents[["ICUSTAY_ID","SUBJECT_ID","HADM_ID","ITEMID","CHARTTIME","VALUENUM"]].dropna(subset=["VALUENUM"]),
        icustays, "CHARTTIME"
    )
    le3 = labevents.merge(icustays[["SUBJECT_ID","HADM_ID","ICUSTAY_ID","INTIME","OUTTIME"]],
                          on=["SUBJECT_ID","HADM_ID"], how="inner")
    le3 = le3[(le3["CHARTTIME"] >= le3["INTIME"]) & (le3["CHARTTIME"] <= le3["OUTTIME"])]

    X3 = (icustays[["SUBJECT_ID","HADM_ID","ICUSTAY_ID"]]
          .merge(build_lab_features(le3[["SUBJECT_ID","HADM_ID","ICUSTAY_ID","ITEMID","CHARTTIME","VALUENUM"]],
                                    ["SUBJECT_ID","HADM_ID","ICUSTAY_ID"]),
                 on=["SUBJECT_ID","HADM_ID","ICUSTAY_ID"], how="left")
          .merge(build_chart_features(ce3[["SUBJECT_ID","HADM_ID","ICUSTAY_ID","ITEMID","CHARTTIME","VALUENUM"]],
                                      ["SUBJECT_ID","HADM_ID","ICUSTAY_ID"]),
                 on=["SUBJECT_ID","HADM_ID","ICUSTAY_ID"], how="left")
          .merge(base_hadm, on=["SUBJECT_ID","HADM_ID"], how="left")
          .pipe(lambda d: d[d["ICUSTAY_ID"].isin(y3["ICUSTAY_ID"])])
          .reset_index(drop=True))

    allowed = set(base_hadm["SUBJECT_ID"].dropna().unique())
    X3.drop(index=X3.index[~X3["SUBJECT_ID"].isin(allowed)], inplace=True)
    X3.reset_index(drop=True, inplace=True)
    y3.drop(index=y3.index[~y3["SUBJECT_ID"].isin(allowed)], inplace=True)
    y3.reset_index(drop=True, inplace=True)

    # ===================== Task 2: SOFA (first 24h ICU) =====================
    # ItemIDs for SOFA (MIMIC-III)
    MAP_ITEMS       = {220052, 456}
    GCS_EYE_ITEMS   = {184, 220739}
    GCS_MOTOR_ITEMS = {454, 223901}
    GCS_VERB_ITEMS  = {723, 223900}
    FIO2_ITEMS      = {223835, 3420, 190}
    ITEM_PAO2       = 50821
    ITEM_BILIRUBIN  = 50885
    ITEM_CREATININE = 50912
    ITEM_PLATELETS  = 51265

    ce5 = window_icustay_first24(
        chartevents[["ICUSTAY_ID","SUBJECT_ID","HADM_ID","ITEMID","CHARTTIME","VALUENUM"]].dropna(subset=["VALUENUM"]),
        icustays, "CHARTTIME"
    )
    le5 = labevents.merge(icustays[["SUBJECT_ID","HADM_ID","ICUSTAY_ID","INTIME"]],
                          on=["SUBJECT_ID","HADM_ID"], how="inner")
    le5 = le5[(le5["CHARTTIME"] >= le5["INTIME"]) & (le5["CHARTTIME"] <= le5["INTIME"] + pd.Timedelta(hours=24))]

    X5 = (icustays[["SUBJECT_ID","HADM_ID","ICUSTAY_ID"]]
          .merge(build_lab_features(le5[["SUBJECT_ID","HADM_ID","ICUSTAY_ID","ITEMID","CHARTTIME","VALUENUM"]],
                                    ["SUBJECT_ID","HADM_ID","ICUSTAY_ID"]),
                 on=["SUBJECT_ID","HADM_ID","ICUSTAY_ID"], how="left")
          .merge(build_chart_features(ce5[["SUBJECT_ID","HADM_ID","ICUSTAY_ID","ITEMID","CHARTTIME","VALUENUM"]],
                                      ["SUBJECT_ID","HADM_ID","ICUSTAY_ID"]),
                 on=["SUBJECT_ID","HADM_ID","ICUSTAY_ID"], how="left")
          .merge(base_hadm, on=["SUBJECT_ID","HADM_ID"], how="left")
          .reset_index(drop=True))
    
    sofa_itemids_used = {
        220052, 456,  # MAP
        184, 454, 723, 220739, 223901, 223900,  # GCS components
        223835, 3420, 190,  # FiO2
        50821,  # PaO2
        50885,  # Bilirubin
        50912,  # Creatinine
        51265  # Platelets
    }
    X5 = drop_itemid_features(X5, sofa_itemids_used)

    map_min = (ce5[ce5["ITEMID"].isin(MAP_ITEMS)]
               .groupby("ICUSTAY_ID")["VALUENUM"].min().rename("MAP_min"))
    gcs_eye_min   = (ce5[ce5["ITEMID"].isin(GCS_EYE_ITEMS)].groupby("ICUSTAY_ID")["VALUENUM"].min().rename("GCS_eye_min"))
    gcs_motor_min = (ce5[ce5["ITEMID"].isin(GCS_MOTOR_ITEMS)].groupby("ICUSTAY_ID")["VALUENUM"].min().rename("GCS_motor_min"))
    gcs_verbal_min= (ce5[ce5["ITEMID"].isin(GCS_VERB_ITEMS)].groupby("ICUSTAY_ID")["VALUENUM"].min().rename("GCS_verbal_min"))
    gcs_eye_min   = gcs_eye_min.clip(lower=1, upper=4)
    gcs_motor_min = gcs_motor_min.clip(lower=1, upper=6)
    gcs_verbal_min= gcs_verbal_min.clip(lower=1, upper=5)
    gcs_min24 = (gcs_eye_min + gcs_motor_min + gcs_verbal_min).rename("GCS_min24")

    creat_max = (le5[le5["ITEMID"] == ITEM_CREATININE].groupby("ICUSTAY_ID")["VALUENUM"].max().rename("Creatinine_max"))
    plate_min = (le5[le5["ITEMID"] == ITEM_PLATELETS ].groupby("ICUSTAY_ID")["VALUENUM"].min().rename("Platelets_min"))

    pao2_max = (le5[le5["ITEMID"] == ITEM_PAO2].groupby("ICUSTAY_ID")["VALUENUM"].max().rename("PaO2"))
    fio2_max = (ce5[ce5["ITEMID"].isin(FIO2_ITEMS)].groupby("ICUSTAY_ID")["VALUENUM"].max().rename("FiO2"))
    
    if not fio2_max.empty:
        fio2_max = fio2_max.astype(float)
        fio2_max.loc[fio2_max > 1] = fio2_max.loc[fio2_max > 1] / 100.0
    bilir_max = (le5[le5["ITEMID"] == ITEM_BILIRUBIN].groupby("ICUSTAY_ID")["VALUENUM"].max().rename("Bilirubin_max"))

    res5 = icustays[["SUBJECT_ID","HADM_ID","ICUSTAY_ID"]].drop_duplicates().copy()
    for s in [map_min, gcs_min24, gcs_eye_min, gcs_motor_min, gcs_verbal_min, creat_max, plate_min, pao2_max, fio2_max, bilir_max]:
        res5 = res5.merge(s, on="ICUSTAY_ID", how="left")

    def sofa_cardio_from_map(v):
        if pd.isna(v): return np.nan
        return 0 if v >= 70 else 1
    def sofa_cns_from_gcs(g):
        if pd.isna(g): return np.nan
        g = int(g)
        return 0 if g==15 else 1 if g>=13 else 2 if g>=10 else 3 if g>=6 else 4
    def sofa_renal_from_creat(c):
        if pd.isna(c): return np.nan
        return 0 if c < 1.2 else 1 if c < 2.0 else 2 if c < 3.5 else 3 if c < 5.0 else 4
    def sofa_coag_from_plts(p):
        if pd.isna(p): return np.nan
        return 0 if p >= 150 else 1 if p >= 100 else 2 if p >= 50 else 3 if p >= 20 else 4
    def sofa_resp_from_pf(pao2, fio2):
        if pd.isna(pao2) or pd.isna(fio2) or fio2 <= 0: return np.nan
        r = pao2 / fio2
        return 0 if r >= 400 else 1 if r >= 300 else 2 if r >= 200 else 3 if r >= 100 else 4
    def sofa_hep_from_bil(b):
        if pd.isna(b): return np.nan
        return 0 if b < 1.2 else 1 if b < 2.0 else 2 if b < 6.0 else 3 if b < 12.0 else 4

    res5["SOFA_cardio"] = res5["MAP_min"].apply(sofa_cardio_from_map).astype("float32")
    res5["SOFA_cns"]    = res5["GCS_min24"].apply(sofa_cns_from_gcs).astype("float32")
    res5["SOFA_renal"]  = res5["Creatinine_max"].apply(sofa_renal_from_creat).astype("float32")
    res5["SOFA_coag"]   = res5["Platelets_min"].apply(sofa_coag_from_plts).astype("float32")
    res5["SOFA_resp"]   = res5.apply(lambda r: sofa_resp_from_pf(r.get("PaO2"), r.get("FiO2")), axis=1).astype("float32")
    res5["SOFA_hep"]    = res5["Bilirubin_max"].apply(sofa_hep_from_bil).astype("float32")

    res5["SOFA_total"] = res5[["SOFA_resp","SOFA_coag","SOFA_hep","SOFA_cardio","SOFA_cns","SOFA_renal"]].sum(axis=1, skipna=True).astype("float32")
   
    res5["SOFA_total_partial"] = res5[["SOFA_cardio","SOFA_cns","SOFA_renal","SOFA_coag"]].sum(axis=1, skipna=True).astype("float32")

    score_col = np.where(
        res5[["SOFA_resp","SOFA_hep"]].notna().any(axis=1),
        "SOFA_total", "SOFA_total_partial"
    )
   
    bins = [-np.inf, 2, 7, 11, np.inf]
    labels_num = [0, 1, 2, 3]
    sev_total   = pd.cut(res5["SOFA_total"], bins=bins, labels=labels_num)
    sev_partial = pd.cut(res5["SOFA_total_partial"], bins=bins, labels=labels_num)
    res5["SOFA_severity_4cls"] = np.where(
        score_col == "SOFA_total",
        sev_total.astype("Int64"),
        sev_partial.astype("Int64")
    )

    y5 = res5[["SUBJECT_ID","HADM_ID","ICUSTAY_ID","SOFA_severity_4cls","SOFA_total","SOFA_total_partial"]].copy()

    allowed5 = set(base_hadm["SUBJECT_ID"].dropna().unique()) 
    X5.drop(index=X5.index[~X5["SUBJECT_ID"].isin(allowed5)], inplace=True)
    X5.reset_index(drop=True, inplace=True)
    y5.drop(index=y5.index[~y5["SUBJECT_ID"].isin(allowed5)], inplace=True)
    y5.reset_index(drop=True, inplace=True)

    return (X3, y3), (X5, y5)

def save_views(task_id, X, Y_task):
    os.makedirs(f"task_{task_id}", exist_ok=True)
    keys = X[["SUBJECT_ID", "HADM_ID"]].dropna()
    keys_tuples = set(keys.itertuples(index=False, name=None))
    
    Y_task_filtered = Y_task[Y_task[["SUBJECT_ID", "HADM_ID"]].apply(tuple, axis=1).isin(keys_tuples)].copy()
    Y_task_filtered.reset_index(drop=True, inplace=True)
    
    demo_cols = [c for c in ["AGE", "GENDER", "MARITAL_STATUS", "ETHNICITY"] if c in X.columns]
    
    if demo_cols:
        X[demo_cols].to_csv(f"task_{task_id}/view_demo.csv", index=False)
    
    pat = re.compile(r'^(?:\d{3}|[EV]\d{2})$', flags=re.IGNORECASE)
    comorb_cols = [c for c in X.columns
                   if c not in demo_cols and pat.fullmatch(str(c)) is not None]
    lab_cols = [col for col in X.columns if col.startswith("lab_")]
    vital_cols = [col for col in X.columns if col.startswith("vital_")]

    X[demo_cols].to_csv(f"task_{task_id}/view_demo.csv", index=False)
    X[comorb_cols].to_csv(f"task_{task_id}/view_comorb.csv", index=False)
    X[lab_cols].to_csv(f"task_{task_id}/view_lab.csv", index=False)
    X[vital_cols].to_csv(f"task_{task_id}/view_vital.csv", index=False)
    Y_task_filtered.to_csv(f"task_{task_id}/Y_task{task_id}.csv", index=False)

def zip_folder(folder_path):
    zip_path = f"{folder_path}.zip"
    with ZipFile(zip_path, "w") as zipf:
        for root, _, files in os.walk(folder_path):
            for file in files:
                zipf.write(os.path.join(root, file), arcname=file)
    return zip_path


def read_csv_gz_in_zip(zip_path: str, inner_dir: str, filename: str, **kwargs) -> pd.DataFrame:
    """
    Read filename (for example. 'ADMISSIONS.csv.gz') contained in inner_dir into zip folder.
    Example of member: 'mimiciii-clinical-database-1.4/ADMISSIONS.csv.gz'
    """
    member = f"{inner_dir}/{filename}"
    with ZipFile(zip_path) as z:
        with z.open(member) as zf:
            with gzip.open(zf, mode="rt") as f:
                return pd.read_csv(f, **kwargs)

def main():
    
    zip_path = r"/raid/users/xyzzzzzzz/multivew/codeExportMTMVO/mimicIII/mimic-iii-clinical-database-1.4.zip"
    inner_dir = "mimic-iii-clinical-database-1.4"

    # --- PATIENTS ---
    patients = read_csv_gz_in_zip(
        zip_path, inner_dir, "PATIENTS.csv.gz",
        parse_dates=["DOB", "DOD", "DOD_HOSP"],
        infer_datetime_format=True
    )
    patients = patients[patients["DOB"].notna()]
    patients = patients.sort_values(by=["SUBJECT_ID"])
    patients.reset_index(drop=True, inplace=True)

    # --- ADMISSIONS ---
    admissions = read_csv_gz_in_zip(
        zip_path, inner_dir, "ADMISSIONS.csv.gz",
        parse_dates=["ADMITTIME", "DISCHTIME", "DEATHTIME"],
        infer_datetime_format=True
    )
    admissions = admissions[admissions["HADM_ID"].notna()]
    admissions = admissions[admissions["ADMITTIME"].notna()]
    admissions = admissions[admissions["DISCHTIME"].notna()]
    admissions = admissions.sort_values(by=["SUBJECT_ID"])
    admissions.reset_index(drop=True, inplace=True)

    # --- DIAGNOSES_ICD ---
    diagnoses = read_csv_gz_in_zip(zip_path, inner_dir, "DIAGNOSES_ICD.csv.gz")
    diagnoses = diagnoses[diagnoses["ICD9_CODE"].notna()].reset_index(drop=True)

    # --- ICUSTAYS ---
    icustays = read_csv_gz_in_zip(
        zip_path, inner_dir, "ICUSTAYS.csv.gz",
        usecols=["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "INTIME", "OUTTIME", "LOS"],
        parse_dates=["INTIME", "OUTTIME"],
        infer_datetime_format=True
    )
    icustays["INTIME"] = pd.to_datetime(icustays["INTIME"])
    icustays["OUTTIME"] = pd.to_datetime(icustays["OUTTIME"])
    icustays = icustays[icustays["ICUSTAY_ID"].notna()]
    icustays = icustays[icustays["HADM_ID"].notna()]
    icustays = icustays[icustays["INTIME"].notna()]
    icustays = icustays[icustays["OUTTIME"].notna()]
    icustays = icustays[icustays["LOS"].notna()]
    icustays = icustays.sort_values(by=["SUBJECT_ID", "HADM_ID"])
    icustays.reset_index(drop=True, inplace=True)


    # --- LABEVENTS ---
    labevents = read_csv_gz_in_zip(
        zip_path, inner_dir, "LABEVENTS.csv.gz",
        usecols=["SUBJECT_ID", "HADM_ID", "ITEMID", "CHARTTIME", "VALUENUM", "VALUEUOM"],
        parse_dates=["CHARTTIME"],
        dayfirst=True,
        date_parser=lambda x: pd.to_datetime(
        x, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    )
    labevents = labevents[labevents["HADM_ID"].notna()]
    labevents = labevents[labevents["ITEMID"].notna()]
    labevents = labevents[labevents["CHARTTIME"].notna()]
    labevents = labevents[labevents["VALUENUM"].notna()]
    labevents = labevents.sort_values(by=["SUBJECT_ID", "HADM_ID"])
    labevents.reset_index(drop=True, inplace=True)


    chartevents = read_csv_gz_in_zip(
        zip_path, inner_dir, "CHARTEVENTS.csv.gz",
        usecols=["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "ITEMID", "CHARTTIME", "VALUENUM", "VALUEUOM"],
        parse_dates=["CHARTTIME"],
        dayfirst=True,
        date_parser=lambda x: pd.to_datetime(
        x, format="%Y-%m-%d %H:%M:%S", errors="coerce"
        )
    )
    chartevents = chartevents[chartevents["HADM_ID"].notna()]
    chartevents = chartevents[chartevents["ICUSTAY_ID"].notna()]
    chartevents = chartevents[chartevents["ITEMID"].notna()]
    chartevents = chartevents[chartevents["CHARTTIME"].notna()]
    chartevents = chartevents[chartevents["VALUENUM"].notna()]
    chartevents = chartevents.sort_values(by=["SUBJECT_ID", "HADM_ID"])
    chartevents.reset_index(drop=True, inplace=True)

    for df in (labevents, chartevents):
        df["ITEMID"] = df["ITEMID"].astype("int32", copy=False)
        df["SUBJECT_ID"] = df["SUBJECT_ID"].astype("int32", copy=False)
        df["HADM_ID"] = df["HADM_ID"].astype("int32", copy=False)
        if "ICUSTAY_ID" in df: df["ICUSTAY_ID"] = df["ICUSTAY_ID"].astype("int32", copy=False)
        df["VALUENUM"] = pd.to_numeric(df["VALUENUM"], errors="coerce").astype("float32", copy=False)

    (X3, y3), (X5, y5) = make_task_matrices(
        patients, admissions, diagnoses, icustays, labevents, chartevents
    )

    # Task 1
    save_views(task_id=3, X=X3, Y_task=y3[["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "Y_task3_ICU_severity"]])
    # Task 2
    save_views(task_id=5, X=X5, Y_task=y5[["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "SOFA_severity_4cls"]])

    for tid in [3, 5]:
        zip_folder(f"task_{tid}")

if __name__ == "__main__":
    main()
