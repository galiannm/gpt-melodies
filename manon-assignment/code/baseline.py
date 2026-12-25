from collections import Counter
from math import log
from pathlib import Path
import pandas as pd

from gpt import train_data, val_data, vocab_size

OUTPUT_PATH = Path(__file__).resolve().parent / "baselines"
Path(OUTPUT_PATH).mkdir(exist_ok=True)

train = train_data.tolist()
val = val_data.tolist()

counts = Counter(train)
pairs = Counter(zip(train, train[1:]))
contexts = Counter(train[:-1])

losses = {
    "uniform": log(vocab_size),

    "unigram": -sum(
        log((counts[note] + 1) / (len(train) + vocab_size))
        for note in val[1:]
    ) / (len(val) - 1),

    "bigram": -sum(
        log((pairs[note1, note2] + 1) / (contexts[note1] + vocab_size))
        for note1, note2 in zip(val, val[1:])
    ) / (len(val) - 1),
}

results = pd.DataFrame(losses.items(), columns=["model", "val_loss"])
results.to_csv(OUTPUT_PATH / "baselines.csv", index=False)
print(results.round(4).to_string(index=False))