"""Baca ringkasan CSV arsip penelitian; tidak menjalankan eksperimen."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]


def rows(relative):
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    print("HASIL TERSIMPAN: lima seed pipeline pada dataset yang sama")
    print("Delta error titik LIME: target minus native; bukan delta F2/recall.")
    source = "results/lime_control_aggregate/transition_controls_cross_model_summary.csv"
    selected = [r for r in rows(source)
                if r["transition"] == "FN->TP"
                and r["lime_variant"] == "lime_valid_subset"
                and r["metric"] == "local_abs_error"
                and r["statistic"] == "mean_delta"]
    assert len(selected) == 2, "Ringkasan kondisi yang diminta tidak lengkap."
    for row in selected:
        print(f"{row['target_model']}: delta E fitting valid = {float(row['mean']):+.4f}; "
              f"SD = {float(row['sd']):.4f}; n_seed = {row['n_seeds']}")
    print("Sumber:", source)
    source = "results/aggregate/performance_seed_summary.csv"
    native = [r for r in rows(source)
              if r["condition"] == "native_tF2" and r["metric"] == "f2"]
    assert len(native) == 1, "Ringkasan F2 native tidak lengkap."
    print(f"F2 native, ambang F2 = {float(native[0]['mean']):.4f}")
    print("Sumber:", source)
    print("Tidak ada pelatihan ulang atau hasil eksperimen baru pada skrip ini.")


if __name__ == "__main__":
    main()
