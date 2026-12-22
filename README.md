# Production Data Analysis in Python (Volve)

A Python workflow for production data analysis (PDA) on Equinor's Volve open dataset, built step by step from data QC to integrated reservoir surveillance.

## Background

Production data analysis is one of the most cost-effective reservoir surveillance tools because it relies on routinely acquired field data: rates, pressures, choke settings and well tests. Before any decline curve, rate transient or material balance method is trusted, the data has to be QC'd and the well behaviour diagnosed.

This series follows the standard PDA workflow (Data QC → trend analysis → water cut / GOR diagnostics → DCA → RTA → material balance → diagnosis and recommendations) using well 15/9-F-12 as the main storyline. Everything runs in Python, without needing any commercial software open.

## Series Progress

* ✅ Part 1: Data QC & Surveillance Diagnostics
* ✅ Part 2: Multi-model Decline Curve Analysis (DCA) (Arps, SEPD, Duong) + segmentation, forecast uncertainty & incremental reserves
* ✅ Part 3: RTA I - Fetkovich type-curve match + Blasingame diagnostics (F-14, F-12 cross-check)

## Tools Used

* Python 3.10+
* pandas / numpy (data handling and QC)
* scipy (curve fitting, root finding, numerical integration)
* matplotlib (dashboard + animation via `FuncAnimation` and `PillowWriter`)
* openpyxl (reading the Volve Excel file)

## Requirements

```
pip install pandas numpy scipy matplotlib openpyxl pillow
```

## Notes

* Volve volumes are reported in **Sm³** (not bbl). GOR is in Sm³/Sm³ (× 5.615 = scf/STB).
* The BHP gauge on 15/9-F-12 reports `0` instead of blank after Oct 2010, so those rows are treated as missing, not as real pressures.
* Part 2 EUR is a well-level EUR (cumulative oil from the start of the record plus forecast), not a Segment 1-only EUR.
* "Incremental reserves" depends on the no-intervention counterfactual and on the economic limit; treat it as an estimate, not a measurement.
* Segment 2 has only ~20 monthly points, so its model selection and forecast are less constrained.
* Event labels such as "intervention signature" are inferred from production behaviour only and should be confirmed against well history.

## About

Built as part of a self-directed learning project in production data analysis and reservoir surveillance with Python.

This is a work in progress, shared for learning purposes. Feedback and suggestions are very welcome!
