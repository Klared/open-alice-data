"""Which shard of person_papers/ holds a person, shared by the exporters of the app's paper lists."""

N_SHARDS = 64  # keep in sync with src/lib/personPapers.ts


def shard_of(person_id: str) -> int:
    return int(person_id.rsplit("/A", 1)[1]) % N_SHARDS


def num(openalex_id: str) -> int:
    return int(openalex_id.rsplit("/W", 1)[1])
