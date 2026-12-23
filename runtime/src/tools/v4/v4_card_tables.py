#!/usr/bin/env python3
"""Multi-Patch Deterministic Unified AST Card-Table Compiler & Verifier for V4-28M.

Builds a single immutable, SHA256-checksummed AST card-table bundle spanning all historical
BC patches plus live RL patches using ONE deterministic AST opcode vocabulary (`names`) and
ONE frozen opcode priority table (`opcode_counts`) derived strictly from pre-1202 BC DBs
(slots 0..3: 1023, 1023_event=1028, 1120), ensuring:
  1. Zero 1202-only untrained AST opcodes (strictly zero 1202 leakage even in opcode vocab).
  2. 100% cross-process determinism at M=24 truncation ties (tie-break by `(-count, col_id)`).
  3. Zero spurious tokenization drift on unchanged cards across patches (same `opcode_counts`
     priority order for every patch DB, including future `2026xxxx` patches!).

Slot layout (aligned with `bc_s20_v2/common.py` `PATCH_IDX` + `1202`):
  0 : 1023       (gamedata_2026-10-23/GameData.db)
  1 : 1023_event (gamedata_2026-10-28/GameData.db)
  2 : 1120       (GameData_20261120.db)
  3 : 1104       (GameData_20261120.db, exact match to bc_v2 SUMMARY.json)
  4 : 1202       (GameData_20261202.db -- strictly unseen in bc_s20_v2!)

Usage:
  python v4_card_tables.py --out v4_card_tables.pt --vocab-db GameData_vocab.db
"""
import argparse
import collections
import hashlib
import json
import os
import sqlite3
import sys

import numpy as np
import torch

_RL_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rl"))
if _RL_DIR not in sys.path:
    sys.path.insert(0, _RL_DIR)

import card_struct  # noqa: E402
import card_tags  # noqa: E402

VOCAB_DB_DEFAULT = ""
DEFAULT_PATCH_SLOTS: list[tuple[str, str]] = []

# Only pre-1202 BC DBs (slots 0..3) define the AST opcode vocabulary and priority counts
BC_VOCAB_SLOTS = 4


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_unified_opcodes(db_paths: list[str], min_count: int = 3):
    """Build deterministic union AST opcode vocabulary & summed counts strictly from `db_paths`."""
    union_counts = collections.Counter()
    seen = set()
    kept_names = set()
    for db in db_paths:
        if db in seen:
            continue
        seen.add(db)
        assert os.path.exists(db), f"Patch DB missing: {db}"
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        db_counts = collections.Counter()
        for (raw,) in con.execute("SELECT Data FROM cards"):
            c = json.loads(raw)
            if c.get("Id") and c.get("$type") in card_struct.CARD_TYPES:
                for strings, _ in card_struct.card_tokens(c):
                    for s in strings:
                        db_counts[s] += 1
        con.close()
        union_counts.update(db_counts)
        for s, n in db_counts.items():
            if n >= min_count:
                kept_names.add(s)
    names = sorted(kept_names)
    opcode_counts = {s: int(union_counts[s]) for s in names}
    return names, opcode_counts


def compile_patch_db(
    db_path: str,
    names: list[str],
    opcode_counts: dict[str, int],
    vocab_db: str = VOCAB_DB_DEFAULT,
):
    """Deterministically compile a single GameData.db into `(idx[V,7,24], num[V,6,7,3], db_sha256)`.

    Uses frozen `(names, opcode_counts)` with deterministic tie-breaking `(-opcode_counts[s], col_id)`
    so identical cards across different patches always tokenize identically regardless of PYTHONHASHSEED.
    """
    assert os.path.exists(db_path), f"Patch DB missing: {db_path}"
    assert os.path.exists(vocab_db), f"Vocab DB missing: {vocab_db}"

    prev_vocab_fn = card_tags.vocab_db
    try:
        card_tags.vocab_db = lambda: vocab_db
        ids = card_tags.vocab_ids()
    finally:
        card_tags.vocab_db = prev_vocab_fn

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cards = {}
    for (data,) in con.execute("SELECT Data FROM cards"):
        c = json.loads(data)
        if c.get("Id") and c.get("$type") in card_struct.CARD_TYPES:
            cards[c["Id"].lower()] = c
    con.close()

    K, M, NUM = card_struct.K, card_struct.M, card_struct.NUM
    TIERS = card_struct.TIERS
    column = {s: i + 1 for i, s in enumerate(names)}  # 0 = none
    idx = np.zeros((len(ids) + 1, 1 + K, M), dtype=np.int32)
    num = np.zeros((len(ids) + 1, 6, 1 + K, NUM), dtype=np.float32)

    for row, guid in enumerate(ids, start=1):
        card = cards.get(guid)
        if card is None:
            continue
        attrs = card_struct.tier_attributes(card)
        start = card.get("StartingTier") if card.get("StartingTier") in TIERS else "Bronze"
        tokens = card_struct.card_tokens(card)
        for k, (strings, refs) in enumerate(tokens):
            cols = sorted(
                (column[s] for s in strings if s in column),
                key=lambda c: (-opcode_counts.get(names[c - 1], 0), c),
            )[:M]
            idx[row, k, :len(cols)] = cols
            for t in range(6):
                at = attrs[TIERS[t - 1] if t else start]
                values = [at[r] for r in refs if r in at][:NUM - 1]
                for j, v in enumerate(values):
                    num[row, t, k, j] = card_struct.scale(float(v))
                num[row, t, k, NUM - 1] = 1.0 if values else 0.0

    # Guarantee row 0 (unknown/padding card) is exact zeros
    idx[0] = 0
    num[0] = 0.0
    return torch.from_numpy(idx), torch.from_numpy(num), file_sha256(db_path)


def build_bundle(out_path: str, patch_slots=None, vocab_db: str = VOCAB_DB_DEFAULT, min_count: int = 3):
    patch_slots = patch_slots or DEFAULT_PATCH_SLOTS
    db_paths = [p for _, p in patch_slots]
    # Build unified opcode vocab & priority counts strictly from pre-1202 BC slots!
    bc_dbs = db_paths[:min(BC_VOCAB_SLOTS, len(db_paths))]
    names, opcode_counts = collect_unified_opcodes(bc_dbs, min_count=min_count)

    idx_list, num_list, shas, patch_names = [], [], [], []
    cache = {}
    for pname, db_path in patch_slots:
        if db_path not in cache:
            cache[db_path] = compile_patch_db(db_path, names, opcode_counts, vocab_db=vocab_db)
        ix, nu, sha = cache[db_path]
        idx_list.append(ix.clone())
        num_list.append(nu.clone())
        shas.append(sha)
        patch_names.append(pname)

    idx_stack = torch.stack(idx_list, dim=0)  # [P, V, 7, 24]
    num_stack = torch.stack(num_list, dim=0)  # [P, V, 6, 7, 3]
    P, V, T, M = idx_stack.shape
    NUM = num_stack.shape[-1]
    bundle = {
        "patch_names": patch_names,
        "db_paths": db_paths,
        "db_sha256": shas,
        "vocab_db": vocab_db,
        "vocab_db_sha256": file_sha256(vocab_db),
        "names": names,
        "opcode_counts": opcode_counts,
        "names_sha256": hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest(),
        "card_struct": [len(names), T, M, NUM],
        "vocab": V,
        "num_patches": P,
        "idx": idx_stack,
        "num": num_stack,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    torch.save(bundle, tmp)
    os.replace(tmp, out_path)

    print(f"[v4_card_tables] Saved {out_path} | P={P} V={V} card_struct={bundle['card_struct']} "
          f"names_sha={bundle['names_sha256'][:12]}", flush=True)
    for i, (pn, sha) in enumerate(zip(patch_names, shas)):
        print(f"  slot {i}: {pn:12s} sha256={sha[:16]}...", flush=True)
    for a, b in ((0, 1), (1, 2), (0, 2), (2, 4)):
        if b < P:
            di = (idx_stack[a] != idx_stack[b]).flatten(1).any(1)
            dn = (num_stack[a] != num_stack[b]).flatten(1).any(1)
            print(f"  diff {patch_names[a]} vs {patch_names[b]}: idx={int(di.sum())} num={int(dn.sum())} any={int((di|dn).sum())}", flush=True)
    return bundle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="v4_card_tables.pt")
    ap.add_argument("--vocab-db", required=True)
    ap.add_argument("--min-count", type=int, default=3)
    args = ap.parse_args()
    build_bundle(args.out, vocab_db=args.vocab_db, min_count=args.min_count)


if __name__ == "__main__":
    main()
