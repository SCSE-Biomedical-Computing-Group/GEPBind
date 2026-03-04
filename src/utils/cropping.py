import random
from typing import List, Tuple


def get_crop(seq: str, max_len: int, mode: str, seed: int, train: bool) -> Tuple[str, int, int]:
    seq = seq or ""
    n = len(seq)
    if n <= max_len:
        return seq, 0, n

    max_start = n - max_len
    if not train and mode == "center":
        start = max_start // 2
    elif mode == "random":
        rng = random.Random(seed)
        start = rng.randint(0, max_start)
    else:
        start = max_start // 2

    end = start + max_len
    return seq[start:end], start, end


def get_multicrops(
    seq: str,
    max_len: int,
    k: int,
    mode: str,
    seed: int,
    train: bool,
) -> List[Tuple[str, int, int]]:
    seq = seq or ""
    n = len(seq)
    if n <= max_len or k <= 1:
        crop, start, end = get_crop(seq, max_len, mode, seed, train)
        return [(crop, start, end)]

    max_start = n - max_len
    if train and mode == "random":
        rng = random.Random(seed)
        starts = [rng.randint(0, max_start) for _ in range(k)]
    elif mode == "even":
        if k == 1:
            starts = [max_start // 2]
        else:
            starts = [
                int(round(i * max_start / (k - 1)))
                for i in range(k)
            ]
    else:
        starts = [max_start // 2]

    crops = []
    for start in starts:
        end = start + max_len
        crops.append((seq[start:end], start, end))
    return crops
