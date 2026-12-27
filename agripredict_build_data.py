"""AgricPredict data build.

Rebuilds every number shown on the AgricPredict website from three public files:
  1. CDC PLACES County Data (GIS Friendly Format), 2025 release (CSV)
  2. USDA ERS Food Environment Atlas, 2025 data (ZIP with StateAndCountyData.csv)
  3. USDA ERS County Typology Codes, 2025 edition (CSV, long format)

Outputs (written to OUT):
  site_data.json              data embedded in the website
  county_table.csv            one row per county, every displayed value
  model_coefficients.csv      standardized ridge coefficients
  model_validation.csv        leave-states-out predictions for training counties
  headline_numbers.txt        summary numbers quoted on the site

Usage: python agripredict_build_data.py PLACES.csv atlas.zip typology.csv OUTDIR
"""
import sys, os, json, zipfile
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_predict

PLACES, ATLAS, TYPO, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)

# ---------- load ----------
pl = pd.read_csv(PLACES, dtype={"CountyFIPS": str})
pl["CountyFIPS"] = pl.CountyFIPS.str.zfill(5)
pl["TotalPopulation"] = pd.to_numeric(pl.TotalPopulation.astype(str).str.replace(",", ""), errors="coerce")
pl["TotalPop18plus"] = pd.to_numeric(pl.TotalPop18plus.astype(str).str.replace(",", ""), errors="coerce")

z = zipfile.ZipFile(ATLAS)
fe = pd.read_csv(z.open("StateAndCountyData.csv"), dtype={"FIPS": str})
fe["FIPS"] = fe.FIPS.str.zfill(5)
ATLAS_VARS = ["POVRATE21", "DEEPPOVRATE21", "CHILDPOVRATE21", "MEDHHINC21", "PCT_LACCESS_LOWI19",
              "PCT_LACCESS_HHNV19", "PCT_65OLDER20", "PCT_18YOUNGER20", "PCT_NHBLACK20", "PCT_HISP20",
              "PCT_NHNA20", "METRO23", "PERPOV17_21", "GROCPTH20", "CONVSPTH20", "DSPTH20", "SNAPSPTH23",
              "FMRKTPTH18", "PCT_FMRKT_SNAP18", "DIRSALES_FARMS17", "PC_DIRSALES17", "VEG_FARMS17",
              "ORCHARD_FARMS17", "CSA23", "FOODHUB23", "ONFARM_MARKET23", "SLHOUSE17",
              "PCT_DIABETES_ADULTS19", "PCT_OBESE_ADULTS22"]
fe = fe[fe.Variable_Code.isin(ATLAS_VARS)].copy()
fe["Value"] = pd.to_numeric(fe.Value, errors="coerce")
atlas = fe.pivot_table(index="FIPS", columns="Variable_Code", values="Value", aggfunc="first")

ty = pd.read_csv(TYPO, dtype=str)
ty["FIPStxt"] = ty.FIPStxt.str.zfill(5)
ty["Value"] = pd.to_numeric(ty.Value, errors="coerce")
typo = ty.pivot_table(index="FIPStxt", columns="Attribute", values="Value", aggfunc="first")

keep = ["StateAbbr", "StateDesc", "CountyName", "TotalPopulation", "TotalPop18plus", "FOODINSECU_CrudePrev",
        "FOODSTAMP_CrudePrev", "DIABETES_CrudePrev", "OBESITY_CrudePrev", "BPHIGH_CrudePrev", "LACKTRPT_CrudePrev"]
d = pl.set_index("CountyFIPS")[keep].join(atlas).join(typo)

# ---------- clean ----------
for c in ATLAS_VARS:
    d.loc[d[c].isin([-9999, -8888]), c] = np.nan          # ERS missing-value codes
for c in typo.columns:
    d.loc[(d[c] == 99) | (d[c] < 0), c] = np.nan         # ERS: 99 / -1 = not classified
pop10k = d.TotalPopulation / 1e4
for c in ["DIRSALES_FARMS17", "VEG_FARMS17", "ORCHARD_FARMS17", "CSA23", "ONFARM_MARKET23", "SLHOUSE17"]:
    d[c + "_p10k"] = d[c] / pop10k
d["LOG_INC"] = np.log(d.MEDHHINC21)
# Health fallback: where PLACES 2025 has no estimate (KY, PA), use the older CDC county estimates in the Atlas
d["HEALTH_SRC"] = np.where(d.DIABETES_CrudePrev.notna(), "places2025", "atlas")
d["DIAB"] = d.DIABETES_CrudePrev.fillna(d.PCT_DIABETES_ADULTS19)
d["OBES"] = d.OBESITY_CrudePrev.fillna(d.PCT_OBESE_ADULTS22)

# ---------- predictive model ----------
X_COLS = ["POVRATE21", "DEEPPOVRATE21", "CHILDPOVRATE21", "LOG_INC", "PCT_LACCESS_LOWI19", "PCT_LACCESS_HHNV19",
          "PCT_65OLDER20", "PCT_18YOUNGER20", "PCT_NHBLACK20", "PCT_HISP20", "PCT_NHNA20", "METRO23",
          "PERPOV17_21", "GROCPTH20", "CONVSPTH20", "DSPTH20", "SNAPSPTH23", "FMRKTPTH18",
          "DIRSALES_FARMS17_p10k", "VEG_FARMS17_p10k", "ORCHARD_FARMS17_p10k", "CSA23_p10k",
          "ONFARM_MARKET23_p10k", "SLHOUSE17_p10k", "PC_DIRSALES17", "High_Farming_2025",
          "Low_Employment_2025", "Population_Loss_2025", "Housing_Stress_2025", "Low_PostSecondary_Ed_2025"]
LABELS = {"POVRATE21": "Poverty rate", "DEEPPOVRATE21": "Deep poverty rate", "CHILDPOVRATE21": "Child poverty rate",
          "LOG_INC": "Median household income (log)", "PCT_LACCESS_LOWI19": "Low income and far from a store",
          "PCT_LACCESS_HHNV19": "No car and far from a store", "PCT_65OLDER20": "Share aged 65+",
          "PCT_18YOUNGER20": "Share under 18", "PCT_NHBLACK20": "Share Black", "PCT_HISP20": "Share Hispanic",
          "PCT_NHNA20": "Share American Indian / Alaska Native", "METRO23": "Metro county",
          "PERPOV17_21": "Persistent-poverty county", "GROCPTH20": "Grocery stores per 1,000",
          "CONVSPTH20": "Convenience stores per 1,000", "DSPTH20": "Dollar stores per 1,000",
          "SNAPSPTH23": "SNAP-authorized stores per 1,000", "FMRKTPTH18": "Farmers' markets per 1,000",
          "DIRSALES_FARMS17_p10k": "Farms selling direct to consumers per 10,000",
          "VEG_FARMS17_p10k": "Vegetable farms per 10,000", "ORCHARD_FARMS17_p10k": "Orchard farms per 10,000",
          "CSA23_p10k": "CSA farms per 10,000", "ONFARM_MARKET23_p10k": "On-farm markets per 10,000",
          "SLHOUSE17_p10k": "Small slaughterhouses per 10,000", "PC_DIRSALES17": "Direct farm sales per person",
          "High_Farming_2025": "Farming-dependent county", "Low_Employment_2025": "Low-employment county",
          "Population_Loss_2025": "Population-loss county", "Housing_Stress_2025": "Housing-stress county",
          "Low_PostSecondary_Ed_2025": "Low post-secondary education county"}
Y = "FOODINSECU_CrudePrev"
model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
tr = d[d[Y].notna()]
cv = GroupKFold(n_splits=10)
cvpred = cross_val_predict(model, tr[X_COLS], tr[Y], groups=tr.StateAbbr, cv=cv)
resid = tr[Y] - cvpred
r2 = 1 - (resid ** 2).sum() / ((tr[Y] - tr[Y].mean()) ** 2).sum()
mae = resid.abs().mean()
rmse = np.sqrt((resid ** 2).mean())
model.fit(tr[X_COLS], tr[Y])
d["FI_MODEL"] = model.predict(d[X_COLS])
coef = pd.DataFrame({"variable": X_COLS, "label": [LABELS[c] for c in X_COLS],
                     "std_coef": model[-1].coef_}).sort_values("std_coef", key=abs, ascending=False)
alpha = model[-1].alpha_
# 90% prediction band from held-out residuals
band = float(np.quantile(resid.abs(), 0.90))

d["FI"] = d[Y].where(d[Y].notna(), d.FI_MODEL)
d["FI_SRC"] = np.where(d[Y].notna(), "cdc", "model")

# ---------- local farm-system strength and double burden ----------
FARM = ["DIRSALES_FARMS17_p10k", "VEG_FARMS17_p10k", "FMRKTPTH18", "CSA23_p10k", "ONFARM_MARKET23_p10k"]
ranks = d[FARM].rank(pct=True) * 100
d["FARM_STRENGTH"] = ranks.mean(axis=1, skipna=True)
d["FI_PCT"] = d.FI.rank(pct=True) * 100
d["BURDEN"] = (d.FI_PCT + (100 - d.FARM_STRENGTH)) / 2
d["BURDEN_FLAG"] = ((d.FI_PCT >= 75) & (d.FARM_STRENGTH <= 25)).astype(int)
d["N_FOODINSEC"] = d.TotalPop18plus * d.FI / 100

# ---------- outputs ----------
def r(x, k=4):
    return None if pd.isna(x) else round(float(x), k)

rows = []
for f, x in d.iterrows():
    rows.append({"f": f, "n": x.CountyName, "s": x.StateAbbr, "st": x.StateDesc, "p": r(x.TotalPopulation, 0),
                 "a": r(x.TotalPop18plus, 0), "fi": r(x.FI), "src": x.FI_SRC, "fm": r(x.FI_MODEL),
                 "snap": r(x.FOODSTAMP_CrudePrev), "db": r(x.DIAB), "ob": r(x.OBES), "hs": x.HEALTH_SRC,
                 "bp": r(x.BPHIGH_CrudePrev), "pv": r(x.POVRATE21), "inc": r(x.MEDHHINC21, 0),
                 "la": r(x.PCT_LACCESS_LOWI19), "nv": r(x.PCT_LACCESS_HHNV19),
                 "ds": r(x.DIRSALES_FARMS17_p10k), "vg": r(x.VEG_FARMS17_p10k), "fmk": r(x.FMRKTPTH18),
                 "csa": r(x.CSA23_p10k), "ofm": r(x.ONFARM_MARKET23_p10k), "fsn": (None if (pd.isna(x.FMRKTPTH18) or x.FMRKTPTH18 == 0) else r(x.PCT_FMRKT_SNAP18)),
                 "hf": r(x.High_Farming_2025, 0), "pp": r(x.PERPOV17_21, 0), "mt": r(x.METRO23, 0),
                 "fsg": r(x.FARM_STRENGTH), "fip": r(x.FI_PCT), "bur": r(x.BURDEN), "bf": int(x.BURDEN_FLAG),
                 "nfi": r(x.N_FOODINSEC, 0)})

val = pd.DataFrame({"fips": tr.index, "state": tr.StateAbbr, "cdc": tr[Y].values, "pred": cvpred})
nat_fi = (d.N_FOODINSEC.sum() / d.TotalPop18plus.sum()) * 100
model_info = {"r2": r(r2), "mae": r(mae), "rmse": r(rmse), "band90": r(band), "alpha": r(alpha),
              "n_train": int(len(tr)), "n_states": int(tr.StateAbbr.nunique()),
              "n_pred": int((d.FI_SRC == "model").sum()),
              "pred_states": sorted(d.loc[d.FI_SRC == "model", "StateAbbr"].unique().tolist()),
              "coef": [{"l": a, "v": r(b)} for a, b in zip(coef.label, coef.std_coef)],
              "val": [[r(a, 2), r(b, 2)] for a, b in zip(val.cdc, val.pred)]}
summary = {"n_counties": int(len(d)), "n_burden": int(d.BURDEN_FLAG.sum()),
           "n_burden_nonmetro": int(((d.BURDEN_FLAG == 1) & (d.METRO23 == 0)).sum()),
           "n_pp": int((d.PERPOV17_21 == 1).sum()), "n_hf": int((d.High_Farming_2025 == 1).sum()),
           "adults_fi_millions": r(d.N_FOODINSEC.sum() / 1e6, 2), "nat_fi_pct": r(nat_fi, 2),
           "fi_pp": r(d.loc[d.PERPOV17_21 == 1, "FI"].median()), "fi_nonpp": r(d.loc[d.PERPOV17_21 == 0, "FI"].median())}

json.dump({"counties": rows, "model": model_info, "summary": summary},
          open(os.path.join(OUT, "site_data.json"), "w"), separators=(",", ":"))
d.to_csv(os.path.join(OUT, "county_table.csv"))
coef.to_csv(os.path.join(OUT, "model_coefficients.csv"), index=False)
val.to_csv(os.path.join(OUT, "model_validation.csv"), index=False)
with open(os.path.join(OUT, "headline_numbers.txt"), "w") as fh:
    fh.write(json.dumps({**summary, **{k: v for k, v in model_info.items() if k not in ("val", "coef")}}, indent=2))
print(json.dumps({**summary, **{k: v for k, v in model_info.items() if k not in ("val",)}}, indent=1))
