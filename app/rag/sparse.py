import hashlib
import math
import re
from collections import Counter


class SparseTextEncoder:
    def __init__(self, index_modulo: int = 2_147_483_647) -> None:
        self._index_modulo = index_modulo

    def encode(self, text: str) -> tuple[list[int], list[float]]:
        tokens = self._tokens(text)
        if not tokens:
            return [], []
        counts = Counter(tokens)
        weighted = {
            self._token_index(token): 1.0 + math.log(float(count))
            for token, count in counts.items()
        }
        return list(weighted.keys()), list(weighted.values())

    def _tokens(self, text: str) -> list[str]:
        return [token.casefold() for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9._%-]*", text)]

    def _token_index(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self._index_modulo