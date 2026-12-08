"""Independent accuracy audit. Fails loudly if the data or the reported numbers are wrong.

Checks
  0. Region-matching rule: fixed examples of norm() and unit_region().
  1. Raw data: region shares in panel.csv are recomputed straight from each country's FEWS NET
     file with a simpler rule than the build uses (unit name part equals the OCHA admin-1 name).
  2. Coverage: results/coverage.json agrees with the panel.
  3. No leakage: every feature is dated at or before the cutoff (target - 4 months). The history
     features are rebuilt from the panel's own past targets, and country conflict deaths are
     re-added straight from the raw UCDP files.
  4. Sanity: ranges, duplicates, test rows have forecasts.
  5. Metrics: results/metrics.json is recomputed from results/predictions.csv; the frozen
     3-country results are recomputed from results/three_countries_*.
  6. README: every number in the results tables matches the metrics files.

Run:  python3 src/verify.py   (after build_dataset.py and train_model.py)
"""
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train_model import COLS, DARK_COLS, TEST_FROM, alerts, payout, score  # noqa: E402
from build_dataset import UCDP, UCDP_FILES, WORLD, countries, load_cod, norm, unit_region  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
fails, passes = [], 0


def check(name, ok, detail=""):
    global passes
    if ok:
        passes += 1
        print(f"  ok    {name}")
    else:
        fails.append(name)
        print(f"  FAIL  {name} {detail}")


def pct(x):
    """Half-up percent of a 3-decimal metric, as the dashboard shows it (0.685 -> 69)."""
    return int((Decimal(str(x)) * 100).quantize(Decimal(1), ROUND_HALF_UP))


panel = pd.read_csv(ROOT / "data/processed/panel.csv")
pred = pd.read_csv(ROOT / "results/predictions.csv")
metrics = json.load(open(ROOT / "results/metrics.json"))
coverage = json.load(open(ROOT / "results/coverage.json"))

print("0. region-matching rule")
A1 = pd.DataFrame({"pcode": ["CD1", "CD2", "KE1", "KE2", "HT1"],
                   "names": [["Kasai"], ["Lomami"], ["Trans Nzoia"], ["Mandera"], ["North", "Nord"]]})
A2 = pd.DataFrame({"name": ["Bandiagara"], "parent": ["CD2"]})
GT = pd.DataFrame({"pcode": ["GT1", "GT2"], "names": [["Guatemala"], ["Quiche"]]})
CO = pd.DataFrame({"pcode": ["CO1"], "names": [["Amazonas"]]})
for name, got, want in [
    ("accents, case and generic words dropped", norm("Région de Tombouctou"), "tombouctou"),
    ("'State' dropped", norm("Upper Nile State"), "upper nile"),
    ("'City' dropped", norm("Addis Ababa City"), "addis ababa"),
    ("punctuation to spaces", norm("Nord-Kivu"), "nord kivu"),
    ("distinguishing words kept", norm("Upper Nile") == norm("Nile"), False),
    ("country suffix skipped", unit_region("Fishing and Staples Riverine, Mweka, Kasai, Democratic Republic of "
                                           "the Congo, Congo, The Democratic Republic of the", A1, A2), "CD1"),
    ("right-most admin-1 wins", unit_region("Central Trans Nzoia, Trans Nzoia, Rift Valley, Kenya", A1, A2), "KE1"),
    ("other-language name", unit_region("Torbeck, Les Cayes, Nord, Haiti", A1, A2), "HT1"),
    ("admin-2 gives its parent", unit_region("Center-eastern Millet and Livestock, Bandiagara, Mali", A1, A2), "CD2"),
    ("livelihood-zone name never used", unit_region("Mandera, Somewhere, Kenya", A1, A2), None),
    ("country name is not a region", unit_region("Highlands, Canilla, Quiche, Guatemala", GT, None), "GT2"),
    ("region named like the country", unit_region("Urban, Mixco, Guatemala, Guatemala", GT, None), "GT1"),
    ("admin unit has no zone part", unit_region("Amazonas, Colombia", CO, None, zone_first=False), "CO1"),
    ("zone part ignored", unit_region("Amazonas, Colombia", CO, None), None),
    ("no match gives None", unit_region("Zone, Nowhere, Atlantis", A1, A2), None),
]:
    check(name, got == want, f"got {got!r}")

print("1. raw-data spot check (every country)")
checked, gap = 0, []
for c in countries().itertuples():
    raw = pd.read_csv(WORLD / f"fews_ipc_{c.cc}.csv", low_memory=False, usecols=[
        "geographic_unit_full_name", "unit_type", "fnid", "scenario", "preference_rating", "projection_start", "value"])
    g_ = raw[(raw.scenario == "CS") & raw.value.between(1, 5) & (raw.projection_start.str[:7] > "2024-10")
             & (raw.projection_start.str[:7] < "2025-10")]
    gap.append(g_.assign(cc=c.cc)[["cc", "unit_type", "projection_start"]])
    adm1, _ = load_cod(c.iso3)
    if adm1 is None:
        continue
    raw = raw[(raw.scenario == "CS") & raw.unit_type.isin(["fsc_admin", "fsc_admin_lhz"]) & raw.value.between(1, 5)].copy()
    # simple rule: second-to-last name part equals the OCHA English admin-1 name, letter for letter
    name_to_pc = dict(zip(adm1.name, adm1.pcode))
    raw["pcode"] = raw.geographic_unit_full_name.str.split(", ").str[-2].map(name_to_pc)
    raw["date"] = pd.to_datetime(raw.projection_start).dt.to_period("M").astype(str)
    raw = raw.sort_values("preference_rating", ascending=False).drop_duplicates(["fnid", "date"])
    simple = (raw.dropna(subset=["pcode"]).assign(c=lambda d: d.value >= 3)
              .groupby(["pcode", "date"]).c.agg(["mean", "size"]).reset_index())
    lab = panel[(panel.cc == c.cc) & panel.y_share3.notna()]
    m = lab.merge(simple, left_on=["pcode", "target_date"], right_on=["pcode", "date"])
    m = m[m["size"] == m.n_units]  # only region-dates where the simple rule found every unit the build used
    if len(m) < 20:
        continue
    checked += 1
    check(f"{c.cc}: {len(m)} region-dates re-derived from raw, share matches",
          np.allclose(m.y_share3, m["mean"], atol=1e-9), f"max diff {(m.y_share3 - m['mean']).abs().max():.4f}")
check(f"raw spot check ran for at least 25 countries ({checked})", checked >= 25)
gap = pd.concat(gap)  # every current-situation row dated after October 2024 and before October 2025
check("2025 gap: no regional FEWS NET assessment between October 2024 and October 2025", (gap.unit_type == "admin0").all())
check("2025 gap: README states what the gap does contain",
      (gap.projection_start.str[:7] == "2024-11").all()
      and f"one country-level figure for November 2024 in each of {gap.cc.nunique()} countries" in (ROOT / "README.md").read_text()
      and len(gap) == gap.cc.nunique())

print("2. coverage")
for cc, v in coverage.items():
    n = panel[panel.cc == cc].pcode.nunique()
    check(f"{cc}: coverage.json regions ({v.get('regions', 0)}) = panel regions ({n})", v.get("regions", 0) == n)
check("every FEWS NET country is either in the panel or has a stated reason",
      all(v["included"] or v.get("reason") for v in coverage.values()) and len(coverage) == len(countries()))

cm, ct = (sum(v.get(k_, 0) for v in coverage.values()) for k_ in ("conflict_events_matched", "conflict_events_total"))
check("README conflict match count agrees with coverage.json",
      f"{cm:,} of {ct:,} events in these countries matched ({pct(round(cm / ct, 3))}%)" in (ROOT / "README.md").read_text())

print("3. leakage")
t = pd.PeriodIndex(panel.target_date, freq="M")
k = pd.PeriodIndex(panel.cutoff, freq="M")
check("cutoff is exactly target - 4 months", ((t - k).map(lambda x: x.n) == 4).all())
check("months_since_ipc is never negative", (panel.months_since_ipc.dropna() >= 0).all())
check("dark scenario: newest assessment used is at least 12 months before the cutoff",
      (panel.months_since_ipc_dark.dropna() >= 12).all())

# history features rebuilt from the panel's own targets, using only assessments dated <= cutoff (- 12 in the dark)
ti = np.array(t.year * 12 + t.month)
want = {c_: np.full(len(panel), np.nan) for c_ in ["mean3", "same_season", "mean3_dark", "same_season_dark"]}
for _, g in panel.assign(ti=ti, row=np.arange(len(panel))).groupby("pcode"):
    obs = g.dropna(subset=["y_share3"])
    od, ov = obs.ti.values, obs.y_share3.values
    for T_, row in zip(g.ti.values, g.row.values):
        for lag, sfx in ((4, ""), (16, "_dark")):
            v, d = ov[od <= T_ - lag], od[od <= T_ - lag]
            if len(v):
                want["mean3" + sfx][row] = v[-3:].mean()
                ss = v[d % 12 == T_ % 12]
                want["same_season" + sfx][row] = ss[-1] if len(ss) else np.nan
for c_, w in want.items():
    check(f"{c_} uses only assessments known at the cutoff", np.allclose(panel[c_], w, equal_nan=True, atol=1e-9))
ged = pd.concat([pd.read_csv(UCDP / f, usecols=["country", "date_start", "best"], low_memory=False) for f in UCDP_FILES])
ged["ti"] = pd.to_datetime(ged.date_start).dt.year * 12 + pd.to_datetime(ged.date_start).dt.month
checked = 0
for c in countries().itertuples():
    rows_ = panel[(panel.cc == c.cc) & panel.cf_c12.notna()].drop_duplicates("target_date")
    ev = ged[ged.country == c.country]  # exact country name only; others are covered by the build's alias rule
    if not len(rows_) or not len(ev):
        continue
    kk = np.array(pd.PeriodIndex(rows_.cutoff, freq="M").year * 12 + pd.PeriodIndex(rows_.cutoff, freq="M").month)
    raw12 = [np.log1p(ev[(ev.ti <= k_ - 1) & (ev.ti > k_ - 13)].best.sum()) for k_ in kk]
    checked += 1
    check(f"{c.cc}: 12-month conflict deaths re-added from raw UCDP, ending the month before the cutoff",
          np.allclose(rows_.cf_c12, raw12, atol=1e-9))
check(f"conflict check ran for at least 20 countries ({checked})", checked >= 20)
check("no conflict value after the UCDP files end (Sep 2026)", panel[panel.cutoff > "2026-10"].cf_c12.isna().all())

print("4. sanity")
check("no duplicate region/date rows", not panel.duplicated(["pcode", "target_date"]).any())
for c_ in ["y_share3", "last_share3", "last_share3_dark", "fews_proj_share3"]:
    check(f"{c_} within 0..1", panel[c_].dropna().between(0, 1).all())
pcols = [c_ for c_ in pred.columns if c_.startswith("pred_")]
check("all predictions within 0..1", pred[pcols].stack().dropna().between(0, 1).all())
test = pred[(pred.target_date >= TEST_FROM) & pred.y_share3.notna()]
check(f"test set: {len(test)} rows, all with forecasts", len(test) == metrics["all"]["full"]["n"]
      and test[["pred_full", "pred_dark", "pred_sat", "pred_full_v1", "pred_dark_v1"]].notna().all().all())
check("corrected projection exists only where FEWS NET has a projection",
      pred[pred.pred_hybrid.notna()].fews_proj_share3.notna().all())
check(f"test set spans {test.cc.nunique()} countries, {test.pcode.nunique()} regions",
      test.cc.nunique() == metrics["test_countries"] and test.pcode.nunique() == metrics["test_regions"])

print("5. metrics reproduce")
for key, col in COLS.items():
    check(f"'{key}' recomputed", score(test, col) == metrics["all"][key])
    check(f"paired '{key}' recomputed", score(test[test.last_share3.notna()], col) == metrics["paired"][key])
for key, col in DARK_COLS.items():
    check(f"dark '{key}' recomputed", score(test, col, "last_share3_dark") == metrics["dark"][key])
    check(f"dark paired '{key}' recomputed",
          score(test[test.last_share3_dark.notna()], col, "last_share3_dark") == metrics["dark_paired"][key])

common = test.dropna(subset=list(COLS.values()))
for key, col in COLS.items():
    check(f"common '{key}' recomputed", score(common, col) == metrics["common"][key])


def old(m):
    """A score without the RMSE field, as the frozen 3-country file was written before it existed."""
    return {k_: v for k_, v in m.items() if k_ != "rmse"}


three = json.load(open(ROOT / "results/three_countries_metrics.json"))
tp = pd.read_csv(ROOT / "results/three_countries_predictions.csv")
tt = tp[(tp.target_date >= TEST_FROM) & tp.y_share3.notna()]
for key, col in {"persistence": "pred_persist", "full": "pred_full", "full_conf": "pred_full_conf", "satellite": "pred_sat",
                 "remote": "pred_remote", "fews": "fews_proj_share3", "full_tfm": "pred_full_tfm",
                 "remote_tfm": "pred_remote_tfm"}.items():
    check(f"3 countries: '{key}' recomputed", old(score(tt, col)) == three["all"][key])
for key, col in {"persistence_dark": "pred_persist_dark", "dark": "pred_dark", "dark_conf": "pred_dark_conf",
                 "dark_tfm": "pred_dark_tfm"}.items():
    check(f"3 countries: dark '{key}' recomputed", old(score(tt, col, "last_share3_dark")) == three["dark"][key])

print("6. README")
lookup = {**metrics, "three_all": three["all"], "three_dark": three["dark"]}
readme = (ROOT / "README.md").read_text()


def readme_rows(pattern):
    """Every README table row that matches pattern."""
    return [m_ for m_ in (re.match(pattern, line) for line in readme.splitlines()) if m_]


rows = readme_rows(r"\| .*<!-- (\w+)\.(\w+) --> *\| *(\d+)% *\| *(\d+) of (\d+) *\| *(\d+) points *\| *(\d+) *\|")
for m_ in rows:
    m = lookup[m_.group(1)][m_.group(2)]
    ok = (int(m_.group(3)) == pct(m["accuracy"]) and int(m_.group(4)) == m["onsets_caught"]
          and int(m_.group(5)) == m["onsets"] and int(m_.group(6)) == pct(m["mae"]) and int(m_.group(7)) == m["n"])
    check(f"README row {m_.group(1)}.{m_.group(2)} matches metrics", ok, f"metrics={m}")
check("README results tables were found and checked", len(rows) >= 10, f"rows={len(rows)}")
rows = readme_rows(r"\| .*<!-- rmse:(\w+)\.(\w+) --> *\| *(\d\.\d{3}) *\| *(\d\.\d{3}) *\|")
for m_ in rows:
    m = lookup[m_.group(1)][m_.group(2)]
    check(f"README squared-error row {m_.group(1)}.{m_.group(2)} matches",
          [m_.group(3), m_.group(4)] == [f"{m['mae']:.3f}", f"{m['rmse']:.3f}"], f"metrics={m}")
check("README squared-error table found", len(rows) >= 6, f"rows={len(rows)}")
for kind in ("mae_diff_ci", "rmse_diff_ci"):
    for m_ in re.finditer(r"<!-- %s\.(\w+) -->([^<]*)" % kind, readme):
        v = metrics[kind][m_.group(1)]
        nums = [float(x.replace("−", "-")) for x in re.findall(r"[−-]?\d+\.\d+", m_.group(2))[:3]]
        want_ = [round(v[k_] * 100, 1) for k_ in ("diff", "lo", "hi")]
        check(f"README {kind}.{m_.group(1)} matches", nums == want_, f"README={nums} json={want_}")

print("7. payout trigger")
pj = json.load(open(ROOT / "results/payout.json"))
check("results/payout.json recomputed from predictions.csv", payout(pred) == pj)
rows = readme_rows(r"\| .*<!-- payout\.(\S+) --> *\| *(\d+) *\| *(\d+) *\| *(\d+) of (\d+) *\| *(\d+) of (\d+) *\|")
for m_ in rows:
    r = pj["rules"][m_.group(1)]
    got = [int(g) for g in m_.groups()[1:]]
    want = [r["payouts"], r["false_alarms"], r["hits"], r["crises"], r["new_crises_paid"], r["new_crises"]]
    check(f"README payout row {m_.group(1)} matches", got == want, f"README={got} json={want}")
check("README payout table found with every rule", len(rows) == len(pj["rules"]), f"rows={len(rows)}")
check("README payout case count matches", f"{pj['cases']:,} test cases ({pj['countries']} countries, "
      f"{pj['dates']} assessment dates" in readme)

print("8. early alert")
al = metrics["alerts"]
check("metrics.json alerts recomputed from predictions.csv", alerts(pred) == al)
rows = readme_rows(r"\| .*<!-- alerts\.(\w+) --> *\| *(\d+) \((\d+)%\) *\|")
for m_ in rows:
    v = al["caught"][m_.group(1)]
    want = [int(Decimal(str(v)).quantize(Decimal(1), ROUND_HALF_UP)), pct(round(v / al["alerts"], 3))]
    check(f"README alert row {m_.group(1)} matches", [int(m_.group(2)), int(m_.group(3))] == want, f"want {want}")
check("README alert table has every method", len(rows) == len(al["caught"]), f"rows={len(rows)}")
d_ = al["model_minus_closest"]
check("README alert counts and range match",
      f"{al['cases']:,} test cases ({al['countries']} countries, {al['dates']} assessment dates)" in readme
      and f"{al['slides']} of them slid" in readme and f"among {al['alerts']} alerts" in readme
      and f"catches {d_['diff']} more real slides" in readme and f"(95% range {d_['lo']} to {d_['hi']}," in readme)
h_ = al["hybrid_minus_fews"]
check("README corrected-projection alert difference matches",
      f"<!-- alerts.hybrid_minus_fews --> {h_['diff']} (95% range {h_['lo']} to {h_['hi']})" in readme)

print(f"\n{passes} passed, {len(fails)} failed")
sys.exit(1 if fails else 0)
