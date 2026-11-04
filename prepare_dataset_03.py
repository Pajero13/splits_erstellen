from pathlib import Path
import shutil
import argparse
import sys

import pandas as pd


# ============================================================
# ARGUMENTE
# ============================================================

parser = argparse.ArgumentParser(
    description=(
        "Kopiert Split-Bilder (aus CSV-Dateien) in eine "
        "train/val/test-Ordnerstruktur mit real/ai-Unterordnern."
    )
)

parser.add_argument(
    "--images",
    required=True,
    help="Ordner mit den Quellbildern (nur lesend).",
)

parser.add_argument(
    "--split-dir",
    required=True,
    help="Ordner mit train.csv, val.csv, test.csv.",
)

parser.add_argument(
    "--output",
    required=True,
    help="Name des Zielordners (darf noch nicht existieren).",
)

parser.add_argument(
    "--train",
    type=int,
    default=800,
    help="Erwartete Anzahl Trainingsbilder (Standard: 800).",
)

parser.add_argument(
    "--val",
    type=int,
    default=100,
    help="Erwartete Anzahl Validierungsbilder (Standard: 100).",
)

parser.add_argument(
    "--test",
    type=int,
    default=100,
    help="Erwartete Anzahl Testbilder (Standard: 100).",
)

parser.add_argument(
    "--force",
    action="store_true",
    help=(
        "Zielordner löschen und neu erstellen, falls er "
        "existiert (VORSICHT: überschreibt alles)."
    ),
)

args = parser.parse_args()


# ============================================================
# PFADE
# ============================================================

IMAGE_DIR = Path(args.images)
SPLIT_DIR = Path(args.split_dir)
OUTPUT_DIR = Path(args.output)

TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "val.csv"
TEST_CSV = SPLIT_DIR / "test.csv"


# ============================================================
# GRUNDPRÜFUNGEN
# ============================================================

print("========================================")
print("DATENSATZ VORBEREITEN")
print("========================================")

print("\nPrüfe Dateien...")

required_paths = [
    IMAGE_DIR,
    SPLIT_DIR,
    TRAIN_CSV,
    VAL_CSV,
    TEST_CSV,
]

for path in required_paths:

    if not path.exists():

        raise FileNotFoundError(
            f"Nicht gefunden: {path}"
        )

    print(
        f"  OK: {path}"
    )


# ============================================================
# SCHUTZ GEGEN ÜBERSCHREIBEN
# ============================================================

print("\nPrüfe Zielordner...")

if OUTPUT_DIR.exists():

    if args.force:

        print(
            f"  --force aktiv: lösche existierenden "
            f"Zielordner {OUTPUT_DIR}"
        )

        shutil.rmtree(OUTPUT_DIR)

    else:

        sys.exit(
            f"ABBRUCH: Zielordner {OUTPUT_DIR} existiert "
            f"bereits. Kein Überschreiben ohne --force."
        )

print(
    f"  Zielordner: {OUTPUT_DIR} (neu)"
)


# ============================================================
# CSV-DATEIEN LADEN
# ============================================================

print("\nLade Splits...")

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)
test_df = pd.read_csv(TEST_CSV)

print(f"  Training:   {len(train_df)}")
print(f"  Validation: {len(val_df)}")
print(f"  Test:       {len(test_df)}")


# ============================================================
# ERWARTETE GRÖSSEN PRÜFEN
# ============================================================

if len(train_df) != args.train:
    raise ValueError(
        f"Training enthält {len(train_df)} "
        f"statt {args.train} Bilder."
    )

if len(val_df) != args.val:
    raise ValueError(
        f"Validation enthält {len(val_df)} "
        f"statt {args.val} Bilder."
    )

if len(test_df) != args.test:
    raise ValueError(
        f"Test enthält {len(test_df)} "
        f"statt {args.test} Bilder."
    )


# ============================================================
# ORDNER ERSTELLEN
# ============================================================

print("\nErstelle Ordnerstruktur...")

folders = [
    OUTPUT_DIR / "train" / "real",
    OUTPUT_DIR / "train" / "ai",

    OUTPUT_DIR / "val" / "real",
    OUTPUT_DIR / "val" / "ai",

    OUTPUT_DIR / "test" / "real",
    OUTPUT_DIR / "test" / "ai",
]

for folder in folders:

    folder.mkdir(parents=True, exist_ok=True)

    print(f"  {folder}")


# ============================================================
# BILDER KOPIEREN
# ============================================================

def copy_images(dataframe, split_name):

    destination = OUTPUT_DIR / split_name / "real"

    copied = 0
    missing = []

    print(f"\nKopiere {split_name}-Bilder...")

    for _, row in dataframe.iterrows():

        filename = str(row["filename"])

        source = IMAGE_DIR / filename

        # Zielname: Originaldateiname bleibt erhalten
        destination_filename = Path(filename).name

        target = destination / destination_filename

        if not source.exists():

            missing.append(str(source))
            continue

        # Schutz: Zieldatei darf nicht existieren
        if target.exists():

            sys.exit(
                f"ABBRUCH: Zieldatei existiert bereits: {target}"
            )

        shutil.copy2(source, target)

        copied += 1

        if copied % 100 == 0:

            print(f"  {copied}/{len(dataframe)}")

    if missing:

        print(f"\nWARNUNG: {len(missing)} Bilder fehlen!")

        for path in missing[:10]:
            print(f"  {path}")

        if len(missing) > 10:
            print(f"  ... und {len(missing) - 10} weitere")

        raise RuntimeError(
            "Nicht alle Bilder konnten kopiert werden."
        )

    print(f"  Fertig: {copied} Bilder")

    return copied


# ============================================================
# TRAIN / VAL / TEST KOPIEREN
# ============================================================

train_copied = copy_images(train_df, "train")
val_copied = copy_images(val_df, "val")
test_copied = copy_images(test_df, "test")


# ============================================================
# ABSCHLUSSPRÜFUNG
# ============================================================

print("\n========================================")
print("ABSCHLUSSPRÜFUNG")
print("========================================")

expected = {
    "train": args.train,
    "val": args.val,
    "test": args.test,
}

actual = {
    "train": train_copied,
    "val": val_copied,
    "test": test_copied,
}

all_correct = True

for split in ["train", "val", "test"]:

    expected_count = expected[split]
    actual_count = actual[split]

    status = (
        "OK" if expected_count == actual_count else "FEHLER"
    )

    print(
        f"{split:10s}: "
        f"{actual_count:4d} / {expected_count:4d} "
        f"[{status}]"
    )

    if expected_count != actual_count:
        all_correct = False


# ============================================================
# ABSCHLUSS
# ============================================================

if not all_correct:

    raise RuntimeError("Die Datensatzgrößen stimmen nicht.")

print("\n========================================")
print("DATASET ERFOLGREICH ERSTELLT")
print("========================================")

print(f"\nOrdner: {OUTPUT_DIR}")

print("\nAktueller Stand:")

print(f"  Training:    {train_copied} REAL")
print(f"  Validation:  {val_copied} REAL")
print(f"  Test:        {test_copied} REAL")

print("\nAI-Ordner sind absichtlich noch leer.")

print("\nDie Quelldateien wurden nicht verändert.")

print("\nFertig.")