"""Membuat folder assets/ untuk aplikasi demo. Jalankan sekali setelah eksperimen selesai.

Berkas yang dibutuhkan di folder hasil:
  cheng_224_cache.npz        berisi base, labels, pids (dibuat notebook)
  emb_m2_s0_sc1.npy          embedding Model 2, split 0, skenario 1
  Tabel2_performa_model.csv  opsional, dari aggregate.py
Opsional: --m1c berisi embedding Model 1c (m1c_sc1.npy) untuk perbandingan di aplikasi.

Contoh:
  python prepare_demo_assets.py --hasil "/content/drive/MyDrive/.../hasil" --m1c /content/emb/m1c_sc1.npy

Koleksi demo = citra pasien uji split 0 (seed 1234), sama dengan protokol evaluasi.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

EXPECTED_TEST_PATIENTS = 47  # sesuai laporan: 47 pasien uji per split


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hasil", required=True, type=Path, help="folder hasil eksperimen")
    parser.add_argument("--m1c", type=Path, help="embedding Model 1c (opsional)")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "assets")
    parser.add_argument("--seed", type=int, default=1234, help="SEED_BASE notebook; split 0 memakai seed ini")
    parser.add_argument("--thumb", type=int, default=160, help="sisi thumbnail (piksel)")
    return parser.parse_args()


def require(path):
    if not path.exists():
        raise SystemExit(f"File not found: {path}")
    return path


def test_patients(pids, labels, seed):
    patients = np.array(sorted(set(pids)))
    patient_labels = np.array([labels[pids == p][0] for p in patients])
    _, rest, _, rest_labels = train_test_split(patients, patient_labels, test_size=0.4,
                                               stratify=patient_labels, random_state=seed)
    _, test = train_test_split(rest, test_size=0.5, stratify=rest_labels, random_state=seed)
    return test


def main():
    args = parse_args()
    cache = np.load(require(args.hasil / "cheng_224_cache.npz"))
    images, labels, pids = cache["base"], cache["labels"], cache["pids"]
    model2 = np.load(require(args.hasil / "emb_m2_s0_sc1.npy"))
    if len(model2) != len(labels):
        raise SystemExit(f"Embedding Model 2 ({len(model2)}) tidak cocok dengan jumlah citra ({len(labels)})")

    test_pids = test_patients(pids, labels, args.seed)
    if len(test_pids) != EXPECTED_TEST_PATIENTS:
        print(f"Peringatan: {len(test_pids)} pasien uji, laporan menyebut {EXPECTED_TEST_PATIENTS}. Cek seed.")
    selected = np.where(np.isin(pids, test_pids))[0]

    thumbs_dir = args.out / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    for new_id, source_idx in enumerate(selected):
        thumb = Image.fromarray(images[source_idx]).resize((args.thumb, args.thumb))
        thumb.save(thumbs_dir / f"{new_id}.jpg", quality=88)

    pd.DataFrame({"id": range(len(selected)), "label": labels[selected], "pid": pids[selected]}) \
        .to_csv(args.out / "meta.csv", index=False)
    np.save(args.out / "emb_model2.npy", model2[selected].astype(np.float32))
    if args.m1c:
        np.save(args.out / "emb_model1c.npy", np.load(require(args.m1c))[selected].astype(np.float32))
    table = args.hasil / "Tabel2_performa_model.csv"
    if table.exists():
        shutil.copy(table, args.out / table.name)

    print(f"Selesai: {len(selected)} citra dari {len(test_pids)} pasien uji -> {args.out}")


if __name__ == "__main__":
    main()
