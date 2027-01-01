"""Validate full chat lengths and prompt boundaries without a GPU or model load."""
from collections import Counter
from long_q35 import compact_rows, encode
from still_q35 import processor


if __name__ == '__main__':
    proc = processor()
    counts = Counter()
    for row in compact_rows():
        batch, offset = encode(proc, row)
        if not 0 < offset < batch['input_ids'].size(1) <= 16384:
            raise ValueError(row['group'])
        counts[row['task']] += 1
    print(dict(counts))
