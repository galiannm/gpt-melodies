from pathlib import Path
from mido import MidiFile
import random
import pandas as pd

CODE = Path(__file__).resolve().parent
BIMMUDA = CODE.parents[1] / "finalAssignment_musicDataset" / "BiMMuDa"

# Paste MIDI_NOTE_TO_NAME and midi_to_text_sequence() here.
# Copied from midi2text.py, supplied by Giovanni Di Liberto.


# Match MIDI files to the original lines
lines = (CODE / "data" / "inputMelodies.txt").read_text().splitlines()
lookup = {line.strip(): i for i, line in enumerate(lines)}
assert len(lookup) == len(lines) == 365

rows = []
for path in BIMMUDA.glob("bimmuda_dataset/*/*/*_full.mid"):
    year, position, _ = path.stem.split("_")
    sequence = midi_to_text_sequence(path).strip()

    rows.append({
        "line_index": lookup[sequence],
        "Year": int(year),
        "Position": position.lstrip("0"),
    })

# Add song metadata
metadata = pd.read_csv(
    BIMMUDA / "metadata" / "bimmuda_per_song_metadata.csv",
    dtype={"Position": str},
)

info = pd.DataFrame(rows).merge(
    metadata, on=["Year", "Position"], how="left", validate="one_to_one"
)
info = info.sort_values("line_index")

assert len(info) == 365
assert info["line_index"].is_unique
assert info["Title"].notna().all()

# Reproduce the existing split by shuffling original line indices
order = list(range(len(lines)))
random.Random(0).shuffle(order)

train_end = int(0.8 * len(lines))
val_end = int(0.9 * len(lines))

info["split"] = "train"
info.loc[info["line_index"].isin(order[train_end:val_end]), "split"] = "val"
info.loc[info["line_index"].isin(order[val_end:]), "split"] = "test"

# Save the lookup table
info["decade"] = info["Year"] // 10 * 10
info = info[[
    "line_index", "Year", "decade", "Position", "Title", "Artist",
    "Tonic 1", "Tonic 2", "Mode 1", "BPM 1", "split",
]]
info.to_csv(CODE / "data" / "song_info.csv", index=False)

# Quick checks
print(pd.crosstab(info["decade"], info["split"], margins=True))
print("Median year:", info["Year"].median())
print("Training median year:", info.loc[info["split"] == "train", "Year"].median())
print("Lines ordered by year:", info["Year"].is_monotonic_increasing)