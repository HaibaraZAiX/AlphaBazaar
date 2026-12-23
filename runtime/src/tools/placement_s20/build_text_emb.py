"""Frozen card-text embeddings (Qwen3-Embedding-0.6B) for the optional --text-emb arm of the placement model.

    python build_text_emb.py --dry-run [--include-title]            # 10 card texts + coverage, no model (CPU, seconds)
    python build_text_emb.py --out card_text_emb.pt

Every card of card_struct.load_cards(db) (items, skills, socket effects, music-note socket effects, player effects:
the exact card set of card_struct.build) gets a mechanics-only text, by default WITHOUT its title, so the vector
reflects the rules and not the name:

    Type: Item | Size: Small | Heroes: Vanessa | Tags: Weapon, Damage | Cooldown: 9/8/7s | Rules: Deal 20/30/40 damage; ...

Tooltip placeholders ({ability.0}, {aura.1}, {ability.0.targets}, {aura.3.mod}, {TempoCost}, {custom_0}) are replaced
by the card's tier values (one value per tier the card has, "a/b/c"; durations in seconds); one that cannot be
resolved becomes "X". Texts are embedded with last-token pooling + L2 normalisation (Qwen3-Embedding's recipe;
documents get no instruction prefix) and stored keyed by lowercase Guid, so any GameData's vocab (card_struct.build)
aligns to it with load_text_table(path, vocab).
"""
import argparse
import hashlib
import json
import os
import re
import sys

import card_struct

MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
LOCAL_MODEL = os.environ.get("QWEN_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
DEFAULT_OUT = "card_text_emb.pt"
MS_ATTRS = {"CooldownMax", "FreezeAmount", "SlowAmount", "HasteAmount", "ChargeAmount"}  # milliseconds in GameData
PLACEHOLDER = re.compile(r"\{([^{}]*)\}")
PREFIXES = ("TAuraActionPlayer", "TAuraActionCard", "TAuraAction", "TActionPlayer", "TActionCard", "TAction")


def card_tiers(card):
    """The tiers the card exists at, lowest first, and its attributes at each (carried up)."""
    attrs = card_struct.tier_attributes(card)
    own = [t for t in card_struct.TIERS if t in (card.get("Tiers") or {})]
    return own or ["Bronze"], attrs


def number(v, attr):
    v = float(v) / 1000 if attr in MS_ATTRS else float(v)
    return str(int(v)) if v == int(v) else f"{v:.2f}".rstrip("0").rstrip(".")


def values(card, attr):
    """'a/b/c' over the card's tiers (one value if it never changes), or None if the card lacks attr."""
    tiers, attrs = card_tiers(card)
    seen = [attrs[t][attr] for t in tiers if attr in attrs[t]]
    if not seen:
        return None
    out = []
    for v in seen:
        if not out or out[-1] != v:
            out.append(v)
    return "/".join(number(v, attr) for v in out)


def action_word(action):
    kind = (action or {}).get("$type") or ""
    for p in PREFIXES:
        if kind.startswith(p):
            return kind[len(p):]
    return ""


def self_attr(value):
    if isinstance(value, dict) and value.get("$type") == "TReferenceValueCardAttribute":
        if ((value.get("Target") or {}).get("$type") or "TTargetCardSelf") == "TTargetCardSelf":
            return value.get("AttributeType")
    return None


def fixed(value, attr):
    """A constant (TFixedValue) as text, durations in seconds; tooltips show magnitudes."""
    if isinstance(value, dict) and value.get("$type") == "TFixedValue" and value.get("Value") is not None:
        return number(abs(float(value["Value"])), attr)
    return None


def resolve(card, key):
    """(text, attribute the action modifies or None) for one placeholder (without braces); text None if unknown."""
    tiers, attrs = card_tiers(card)
    names = {a for t in tiers for a in attrs[t]}
    parts = key.split(".")
    if len(parts) == 1:  # {TempoCost}, {custom_0}
        match = next((a for a in names if a.lower() == key.lower()), None)
        return (values(card, match) if match else None), None
    kind = {"ability": "Abilities", "aura": "Auras"}.get(parts[0])
    if kind is None:
        return None, None
    node = (card.get(kind) or {}).get(parts[1].lstrip("e"))
    action = (node or {}).get("Action") or {}
    word, modified = action_word(action), action.get("AttributeType")
    value = action.get("Value") or {}
    if len(parts) == 2:
        attr = self_attr(value)
        if attr is None and word + "Amount" in names:
            attr = word + "Amount"
        if attr is None and modified in names:
            attr = modified
        if attr not in names:
            return fixed(value, modified), None
        return values(card, attr), (modified if "ModifyAttribute" in word else None)
    if parts[2] == "targets":
        for w in (word, re.sub(r"(Start|Stop|Apply|Remove)$", "", word)):
            if w + "Targets" in names:
                return values(card, w + "Targets"), None
        return None, None
    if parts[2] == "mod":
        mod = (value.get("Modifier") or {}).get("Value")
        attr = self_attr(mod)
        return (values(card, attr) if attr in names else fixed(mod, modified)), None
    return None, None


def attribute_name(attr):
    """'PoisonApplyAmount' -> 'Poison', 'CritChance' -> 'Crit Chance' (None for Custom_* and unknown)."""
    if not attr or attr.startswith("Custom") or attr.startswith("Percent"):
        return None
    base = re.sub(r"(Apply)?(Amount|Max)$", "", attr) or attr
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", base)


def fill(card, text):
    """Placeholders replaced by tier values; a modified attribute's name is added where the game shows it
    ('gains {ability.0}' -> 'gains 5/10 Damage') unless the text already names it or a % follows."""
    def one(m):
        got, modified = resolve(card, m.group(1))
        if got is None:
            return "X"
        name = attribute_name(modified)
        after = text[m.end():].lstrip().lower()
        if name and not after.startswith("%") and not after.startswith(name.split()[0].lower()):
            return f"{got} {name}"
        return got
    return PLACEHOLDER.sub(one, text)


def rules(card):
    """The card's tooltips with tier values filled in, joined by '; '."""
    out = []
    for tip in (card.get("Localization") or {}).get("Tooltips") or []:
        text = ((tip or {}).get("Content") or {}).get("Text")
        if text:
            out.append(" ".join(fill(card, text).split()))
    return "; ".join(out)


def card_text(card, include_title=False):
    kind = (card.get("$type") or "")[len("TCard"):]
    tags = list(dict.fromkeys(list(card.get("Tags") or []) + list(card.get("HiddenTags") or [])))
    fields = []
    if include_title:
        fields.append(f"Title: {((card.get('Localization') or {}).get('Title') or {}).get('Text') or ''}")
    fields += [f"Type: {kind}", f"Size: {card.get('Size') or 'None'}",
               f"Heroes: {', '.join(card.get('Heroes') or []) or 'None'}", f"Tags: {', '.join(tags) or 'None'}"]
    cooldown = values(card, "CooldownMax")
    if cooldown and cooldown != "0":
        fields.append(f"Cooldown: {cooldown}s")
    for attr, label in (("AmmoMax", "Ammo"), ("Multicast", "Multicast")):
        v = values(card, attr)
        if v and v not in ("0", "1"):
            fields.append(f"{label}: {v}")
    fields.append(f"Rules: {rules(card) or 'None'}")
    return " | ".join(fields)


def card_texts(db, include_title=False):
    """{lowercase guid: text} for every card of card_struct.load_cards(db), and the cards."""
    cards = card_struct.load_cards(db)
    return {g: card_text(c, include_title) for g, c in sorted(cards.items())}, cards


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def embed(texts, model_path, device, batch=64, max_length=512):
    """L2-normalised last-token embeddings [N, D] (float32, CPU)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModel.from_pretrained(model_path, dtype=dtype).to(device).eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(texts), batch):
            enc = tokenizer(texts[start:start + batch], padding=True, truncation=True, max_length=max_length,
                            return_tensors="pt").to(device)
            if not bool(enc["attention_mask"][:, -1].all()):
                raise RuntimeError("tokenizer must pad on the left for last-token pooling")
            hidden = model(**enc).last_hidden_state[:, -1]
            out.append(F.normalize(hidden.float(), p=2, dim=-1).cpu())
    return torch.cat(out)


def load_text_table(path, vocab, with_meta=False):
    """float32 [V, D] aligned row for row with card_struct.build's vocab (guid -> 1-based row): row 0 and any
    guid the file lacks are zeros. with_meta: (table, meta) with the file's provenance and the coverage."""
    import torch
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if "by_guid" in saved:
        by_guid = saved["by_guid"]
    else:
        by_guid = {g: saved["emb"][n] for n, g in enumerate(saved["guids"])}
    table = torch.zeros(max(vocab.values(), default=0) + 1, int(saved["dim"]), dtype=torch.float32)
    missing = 0
    for guid, row in vocab.items():
        vec = by_guid.get(guid.lower())
        if vec is None:
            missing += 1
        else:
            table[row] = torch.as_tensor(vec, dtype=torch.float32)
    if not with_meta:
        return table
    meta = {"path": os.path.abspath(path), "model_name": saved.get("model_name"), "dim": int(saved["dim"]),
            "include_title": saved.get("include_title"), "db": saved.get("db"), "cards": len(vocab),
            "missing": missing}
    return table, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=card_struct.DEFAULT_DB)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--model-path", default=None,
                        help=f"local model dir (default: HF cache of {MODEL_NAME} if it has weights, else {LOCAL_MODEL})")
    parser.add_argument("--include-title", action="store_true", help="prefix 'Title: <name>' (default: mechanics only)")
    parser.add_argument("--dry-run", action="store_true", help="print 10 texts and coverage; no model is loaded")
    parser.add_argument("--show", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--texts-out", help="also write {guid, type, text} JSONL here")
    args = parser.parse_args()

    texts, cards = card_texts(args.db, args.include_title)
    counts = {}
    for g, c in cards.items():
        counts[c["$type"]] = counts.get(c["$type"], 0) + 1
    leftover = sum("{" in t for t in texts.values())
    unresolved = sum(t.count(" X ") + t.count(" X%") for t in texts.values())
    print(json.dumps({"cards": len(texts), "by_type": counts, "texts_with_braces": leftover,
                      "unresolved_placeholders~": unresolved, "include_title": args.include_title}), flush=True)
    step = max(1, len(texts) // max(1, args.show))
    for g in list(texts)[::step][:args.show]:
        print(f"[{cards[g]['$type']}] {g}\n  {texts[g]}")
    if args.texts_out:
        with open(args.texts_out, "w") as f:
            for g, t in texts.items():
                f.write(json.dumps({"guid": g, "type": cards[g]["$type"], "text": t}) + "\n")
    if args.dry_run:
        return

    import torch
    path = args.model_path
    if path is None:
        from huggingface_hub import snapshot_download
        try:
            path = snapshot_download(MODEL_NAME, local_files_only=True)
            if not os.path.exists(os.path.join(path, "model.safetensors")):
                path = None
        except Exception:  # noqa: BLE001 - no usable cache entry
            path = None
        path = path or LOCAL_MODEL
    print(f"model {MODEL_NAME} from {path} on {args.device}", flush=True)
    guids = list(texts)
    emb = embed([texts[g] for g in guids], path, args.device, args.batch, args.max_length)
    norms = emb.norm(dim=-1)
    print(f"embedded {emb.shape[0]} cards, dim {emb.shape[1]}, norm {norms.min():.4f}..{norms.max():.4f}", flush=True)
    emb16 = emb.half()
    saved = {"model_name": MODEL_NAME, "model_path": os.path.abspath(path),
             "db": {"path": os.path.abspath(args.db), "sha256": sha256(args.db)}, "dim": int(emb.shape[1]),
             "include_title": bool(args.include_title), "pooling": "last_token+l2", "guids": guids, "emb": emb16,
             "by_guid": {g: emb16[n] for n, g in enumerate(guids)}, "texts": texts,
             "by_type": counts}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    torch.save(saved, tmp)
    os.replace(tmp, args.out)
    print(f"-> {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
