"""Checks an install without the game running: the bridge, the weights and the placement model each answer once.

    python python/live_rl/selfcheck.py            # LIVE_RL_CACHE as in scripts/run_advisor.*

Makes up one small Vanessa snapshot (day 1, three encounters to choose from, two items on the board), and asks for the
same things drive.py asks for. Reads no game state, writes nothing into the game's folder, sends no command.
"""
import json
import os
import sqlite3
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drive  # noqa: E402
import bridge as live  # noqa: E402

NEEDED = ("model/model.pt", "model/opponent_copies.tsv", "placer/model.pt", "placer/critic.pt", "placer/card_text_emb.pt",
          "data/vocab_19_2.db", "data/ghost_pool.jsonl")


def templates(db):
    """Three encounters and two small items of Vanessa's from the GameData."""
    encounters, items = [], []
    with sqlite3.connect(db) as connection:
        for card_id, data in connection.execute("SELECT Id, Data FROM cards ORDER BY Id"):
            card = json.loads(data)
            kind, heroes = card.get("$type"), card.get("Heroes") or []
            if kind == "TCardEncounterEvent" and "Vanessa" in heroes and len(encounters) < 3:
                encounters.append((card_id, card["InternalName"]))
            elif kind == "TCardItem" and heroes == ["Vanessa"] and card.get("Size") == "Small" and card.get("StartingTier") == "Bronze" and len(items) < 2:
                items.append((card_id, card["InternalName"]))
    return encounters, items


def snapshot(encounters, items):
    def card(number, template, name, kind, **fields):
        return {"id": f"check_{number}", "template": template, "name": name, "type": kind, "size": "Medium", "tier": "Bronze",
                "owner": None, "section": None, "socket": None, "state": "Alive", "enchant": None, "tags": [],
                "attributes": {}, **fields}
    offers = [card(i, t, f"自检·{n}", "EventEncounter") for i, (t, n) in enumerate(encounters)]
    held = [card(10 + i, t, n, "Item", size="Small", owner="player", section="Hand", socket=f"Socket_{3 + i}")
            for i, (t, n) in enumerate(items)]
    return {
        "seq": 1, "app_state": "ChoiceState",
        "run": {"day": 1, "hour": 1, "victories": 0, "losses": 0, "play_mode": "Unranked", "game_mode_id": None},
        "state": {"name": "Choice", "encounter_id": None, "reroll_cost": None, "rerolls_remaining": None,
                  "selection": [c["id"] for c in offers]},
        "player": {"hero": "Vanessa", "attributes": {"Health": 300, "HealthMax": 300, "Gold": 8, "Income": 5, "Level": 1,
                                                     "Experience": 0, "Prestige": 20}},
        "opponent": None, "cards": offers + held,
    }


def main():
    missing = [name for name in NEEDED if not os.path.exists(os.path.join(live.CACHE, *name.split("/")))]
    if missing:
        sys.exit("[自检] 缺少权重文件：" + "、".join("runtime/" + name for name in missing))
    db, _ = drive.sim_gamedata("client")
    if db is None and not os.path.exists(live.DATA["--db"]):
        print("[自检] 没找到游戏缓存的 GameData.db（先启动一次游戏就会有），这次先用权重包里的 19.2 数据")
        db = live.VOCAB_DB
    started = time.time()
    with live.Bridge(hero="Vanessa", db=db) as bridge:
        print(f"[自检] 沙盒桥接已启动（{time.time() - started:.1f} 秒）")
        started = time.time()
        policy = live.Champion(bridge.header, live_db=bridge.db)
        print(f"[自检] 权重已加载（{time.time() - started:.1f} 秒）")
        state = snapshot(*templates(db or live.DATA["--db"]))
        started = time.time()
        answer = bridge.ask("decide", state, {"seed": 1})
        if not answer.get("options"):
            sys.exit(f"[自检] 桥接没有给出选项：{answer.get('kind')} {answer.get('reason')}")
        p, value = policy.probabilities(answer["record"])
        rows = sorted(((float(p[o["record_index"]]), o["label"]) for o in answer["options"]), reverse=True)
        if not any("自检·" in label for _, label in rows):
            sys.exit(f"[自检] 中文在桥接里变成了乱码：{rows}")
        print(f"[自检] 推理一次 {time.time() - started:.2f} 秒，估值 {value:.2f}，"
              + "，".join(f"{label} {score:.0%}" for score, label in rows))
        started = time.time()
        fight = bridge.ask("prefight", state, answer["memory"], pvp=True)
        print(f"[自检] 摆位与战力估计 {time.time() - started:.2f} 秒，Phi {fight['phi']:.3f}")
        placement = bool(live.placement_args(bridge.db))
    print(f"[自检] 通过{'' if placement else '（摆位模型未启用）'}")


if __name__ == "__main__":
    main()
