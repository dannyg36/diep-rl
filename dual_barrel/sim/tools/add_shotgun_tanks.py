"""Adds diep.io's Shotgun (id 56) and Dual Barrel (id 57) to sim/src/Const/TankDefinitions.json.

Edit the numbers below, then run it again (it replaces its own entries) and rebuild: cd sim && npx tsup

    python sim/tools/add_shotgun_tanks.py

Where each number comes from. The diepcustom formulas are per bullet:
    damage per tick = (7 + 3 * damage points) * damage      health = (2 + 1.5 * penetration points) * health
    reload time (ticks) = 15 * 0.914^(reload points) * reload
Dual Barrel, from the diep.io wiki (pasted by the user):
    penetration 1.2 + 0.9 per point -> health 0.6   (both terms agree)
    damage 3.15 + 1.5 per point     -> damage 0.45 from the base (0.5 from the per-point figure; they disagree).
                                       0.45: 3.15 is exactly 0.9x Shotgun's 3.5, and the per-point 1.5 matches the
                                       Shotgun page word for word, so it was probably copied from there.
    reload 90 ticks, 48 at 7 points -> reload 6     (15 * 0.914^7 * 6 = 48.2)
    left click fires the left cannon, right click the right; each fires 12 bullets in 3 groups of 4.
Shotgun, from the diep.io wiki (pasted by the user):
    12 bullets in 3 groups of 4 "with various speed and spread": speeds 1.1x / 1.0x / 0.9x
    penetration 1.2 + 0.9 per point -> health 0.6
    damage 3.5 + 1.5 per point      -> damage 0.5   (both terms agree)
    reload 60 ticks, 32 at 7 points -> reload 4     (15 * 0.914^7 * 4 = 32.1)
    upgrades from Machine Gun at level 30, to Dual Barrel (and Pellet Shot) at 45.
Screenshot and clip measurements are rough (about +-15%). Shotgun's recoil and lifetime are assumed equal to
Dual Barrel's (measured from a Dual Barrel clip).
"""
import json
from pathlib import Path

DEFS = Path(__file__).resolve().parents[1] / "src" / "Const" / "TankDefinitions.json"
SHOTGUN_ID, DUAL_ID, MACHINE_GUN_ID = 56, 57, 7

# ---- numbers
DUAL = dict(damage=0.45, health=0.6, reload=6.0)               # wiki
SHOTGUN = dict(damage=0.5, health=0.6, reload=4.0)             # wiki
BULLET_SPEED = 1.0                                             # wiki: group speeds are 1.1x/1.0x/0.9x the normal one
GROUPS = [(15.5, 1.1), (15.5, 1.0), (15.5, 0.9)]               # (pellet radius, speed) per group of 4. Speeds: wiki,
                                                               #   and the clip's pellets settle at ~41 units/tick with
                                                               #   max bullet speed, as (20 + 3*7) * 1.0 predicts.
                                                               #   Radius: clip, outline-centre radius 15 px vs the tank's
                                                               #   48 px = 0.31 of the tank (base radius 50)
SCATTER = 2.2                                                  # spread +-11 deg (Barrel.ts: rate * 5 deg), measured from
                                                               #   an in-game screenshot of a volley at ~470 px; rough
LIFE = 0.47                                                    # bullet lifetime factor (x 75 ticks). Clip: every volley
                                                               #   starts fading 84-87 frames (60 fps) after it is fired
                                                               #   = 35 ticks; ~2000 units out at max bullet speed
RECOIL = 0.58                                                  # per pellet (each adds 2 * recoil units/tick backwards).
                                                               #   Clip: firing alternate cannons every 24.8 ticks, the
                                                               #   tank drifted back 5.6 units/tick on average with 10%
                                                               #   friction per tick -> 13.9 per 12-pellet volley
SHOTGUN_LEVEL, SHOTGUN_FROM = 30, MACHINE_GUN_ID               # confirmed by the user: Machine Gun -> Shotgun -> Dual Barrel (tier 3 = level 30)
# Looks, from the wiki's pictures (pasted by the user). Barrels later in the list are drawn on top.
#   Shotgun: a Machine Gun barrel, with a shorter, wider Machine Gun-like barrel over it (drawn only).
#   Dual Barrel: two narrow barrels side by side, with a wide Manager-like barrel over their base (drawn only).
SHOTGUN_GUN = dict(size=95, width=42, trapezoid=True)          # Machine Gun's barrel; fires the pellets
SHOTGUN_COVER = dict(size=75, width=60, trapezoid=True)        # drawn only
DUAL_GUN = dict(size=95, width=17, trapezoid=False)            # each of the two narrow barrels; fires the pellets
DUAL_OFFSET = 10                                               # half the gap between their centres (side by side)
DUAL_COVER = dict(size=81, width=56, trapezoid=True)           # drawn only
# (Dual Barrel sizes measured from an in-game screenshot: tank radius 44 px = 50 units)
# Clip measurements assume the player was level 45 (tank radius 77.4 units = 48 px, so 1.61 units/px).


def barrel(shape: dict, offset: float, n: dict, radius: float, speed: float, trigger: str | None) -> dict:
    # a bullet's radius is its barrel's width / 2 * sizeRatio (Bullet.ts), so radii stay put if a barrel is resized
    b = {"angle": 0, "offset": offset, "size": shape["size"], "width": shape["width"], "delay": 0,
         "reload": n["reload"], "recoil": RECOIL, "isTrapezoid": shape["trapezoid"], "trapezoidDirection": 0,
         "addon": None,
         "bullet": {"type": "bullet", "sizeRatio": round(2 * radius / shape["width"], 4), "health": n["health"],
                    "damage": n["damage"], "speed": speed * BULLET_SPEED, "scatterRate": SCATTER,
                    "lifeLength": LIFE, "absorbtionFactor": 1}}
    if trigger:
        b["trigger"] = trigger
    return b


def cannon(shape: dict, offset: float, n: dict, trigger: str | None) -> list[dict]:
    """12 barrels stacked in one place (one volley = 12 bullets), 3 groups of 4."""
    return [barrel(shape, offset, n, r, v, trigger) for r, v in GROUPS for _ in range(4)]


def cover(shape: dict, n: dict) -> dict:
    """A barrel that is only drawn (trigger "none"): no recoil, never fires."""
    return dict(barrel(shape, 0, n, GROUPS[0][0], 1.0, "none"), recoil=0)


def tank(id_: int, name: str, level: int, upgrades_from: list[int], barrels: list[dict]) -> dict:
    return {
        "id": id_, "name": name, "upgradeMessage": "", "levelRequirement": level,
        "upgrades": [], "upgradesFrom": upgrades_from,
        "flags": {"invisibility": False, "zoomAbility": False, "canClaimSquares": False, "devOnly": False},
        "visibilityRateShooting": 0.23, "visibilityRateMoving": 0.08, "invisibilityRate": 0.03,
        "fieldFactor": 1, "absorbtionFactor": 1, "speed": 1, "maxHealth": 50,
        "preAddon": None, "postAddon": None, "sides": 1, "borderWidth": 15,
        "stats": [{"name": n, "max": 7} for n in ["Movement Speed", "Reload", "Bullet Damage", "Bullet Penetration",
                                                  "Bullet Speed", "Body Damage", "Max Health", "Health Regen"]],
        "barrels": barrels,
    }


def main():
    text = DEFS.read_text()
    data = json.loads(text)
    if len(data) > SHOTGUN_ID:   # our own entries from an earlier run: cut them off the end of the file
        assert [t["name"] for t in data[SHOTGUN_ID:]] == ["Shotgun", "Dual Barrel"], "unexpected entries past id 55"
        cut = text.index('\n    {\n        "id": %d,' % SHOTGUN_ID)
        text = text[:text.rindex("}", 0, cut) + 1] + "\n]\n"
        assert len(json.loads(text)) == SHOTGUN_ID
    new = [tank(SHOTGUN_ID, "Shotgun", SHOTGUN_LEVEL, [SHOTGUN_FROM],
                cannon(SHOTGUN_GUN, 0, SHOTGUN, None) + [cover(SHOTGUN_COVER, SHOTGUN)]),
           tank(DUAL_ID, "Dual Barrel", 45, [SHOTGUN_ID],
                cannon(DUAL_GUN, -DUAL_OFFSET, DUAL, "left") + cannon(DUAL_GUN, DUAL_OFFSET, DUAL, "right")
                + [cover(DUAL_COVER, DUAL)])]
    body = ",\n".join("\n".join("    " + line for line in json.dumps(t, indent=4).splitlines()) for t in new)
    end = text.rstrip().rindex("]")
    out = text[:end].rstrip() + ",\n" + body + "\n]\n"
    data = json.loads(out)
    assert [t["id"] for t in data[SHOTGUN_ID:]] == [SHOTGUN_ID, DUAL_ID] and len(data) == DUAL_ID + 1
    DEFS.write_text(out)
    print(f"wrote Shotgun ({SHOTGUN_ID}) and Dual Barrel ({DUAL_ID}) to {DEFS}")


if __name__ == "__main__":
    main()
