"""Regenerasi ulang file agregasi (daily/weekly/monthly/yearly/hari_libur/pola_per_jam)
dari forecast_hourly.csv + data_bersih.csv yang SUDAH ADA di storage/output/.

Kapan dipakai:
- Setelah app/pipeline/aggregation.py diubah (mis. penambahan kolom
  load_factor_persen) tapi kamu TIDAK mau/tidak perlu retraining XGBoost.
- forecast_hourly.csv TIDAK PERNAH ditulis ulang oleh script ini -- hanya
  dibaca. Model (.pkl) juga tidak disentuh.

Cara pakai:
    cd backend
    python scripts/regenerate_aggregation.py

File yang ditulis ulang:
    storage/output/forecast_daily.csv
    storage/output/forecast_weekly.csv
    storage/output/forecast_monthly.csv
    storage/output/forecast_hari_libur.csv
    storage/output/forecast_pola_per_jam.csv
    storage/output/forecast_yearly.csv   (gabungan Aktual dari data_bersih.csv + Forecast)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from app.config import OUTPUT_DIR
from app.pipeline import aggregation as agg


def main():
    forecast_path = OUTPUT_DIR / "forecast_hourly.csv"
    clean_path = OUTPUT_DIR / "data_bersih.csv"
    config_path = OUTPUT_DIR / "run_config.json"

    if not forecast_path.exists():
        raise SystemExit(
            f"'{forecast_path}' tidak ditemukan. Jalankan training lewat POST /api/train dulu "
            "sebelum menjalankan script ini."
        )

    forecast_df = pd.read_csv(forecast_path)

    forecast_year = 2026
    if config_path.exists():
        with open(config_path) as f:
            forecast_year = json.load(f).get("forecast_year", forecast_year)

    print(f"[regenerate_aggregation] Membaca {forecast_path} ({len(forecast_df)} baris), "
          f"forecast_year={forecast_year}")

    aggregated = agg.aggregate_all(forecast_df, log_fn=print)
    aggregated["daily"].to_csv(OUTPUT_DIR / "forecast_daily.csv", index=False)
    aggregated["hari_libur"].to_csv(OUTPUT_DIR / "forecast_hari_libur.csv", index=False)
    aggregated["pola_per_jam"].to_csv(OUTPUT_DIR / "forecast_pola_per_jam.csv", index=False)
    print("[regenerate_aggregation] daily/hari_libur/pola_per_jam ditulis ulang.")

    if clean_path.exists():
        df_clean = pd.read_csv(clean_path)

        yearly = agg.aggregate_yearly_actual_vs_forecast(df_clean, forecast_df, forecast_year, log_fn=print)
        yearly.to_csv(OUTPUT_DIR / "forecast_yearly.csv", index=False)
        print("[regenerate_aggregation] forecast_yearly.csv (Aktual+Forecast) ditulis ulang.")

        monthly = agg.aggregate_monthly_actual_vs_forecast(df_clean, forecast_df, forecast_year, log_fn=print)
        monthly.to_csv(OUTPUT_DIR / "forecast_monthly.csv", index=False)
        print("[regenerate_aggregation] forecast_monthly.csv (Aktual+Forecast per tahun) ditulis ulang.")

        weekly = agg.aggregate_weekly_actual_vs_forecast(df_clean, forecast_df, forecast_year, log_fn=print)
        weekly.to_csv(OUTPUT_DIR / "forecast_weekly.csv", index=False)
        print("[regenerate_aggregation] forecast_weekly.csv (Aktual+Forecast per tahun) ditulis ulang.")
    else:
        print(f"[regenerate_aggregation] '{clean_path}' tidak ditemukan -> forecast_yearly.csv, "
              "forecast_monthly.csv, forecast_weekly.csv dilewati (butuh data historis untuk baris 'Aktual').")

    print("[regenerate_aggregation] Selesai. forecast_hourly.csv & model .pkl TIDAK diubah.")


if __name__ == "__main__":
    main()
