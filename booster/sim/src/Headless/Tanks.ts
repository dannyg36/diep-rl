/*
    diep-rl headless layer. Licensed AGPL-3.0 like the rest of diepcustom.

    Tank classes, stat builds and bot archetypes.
*/

import { Stat, StatCount, Tank } from "../Const/Enums";
import TankDefinitions, { getTankById } from "../Const/TankDefinitions";
import type { CameraEntity } from "../Native/Camera";

/** Number of tank ids used for one-hot encodings (ids 0..55 in TankDefinitions.json). */
export const NUM_TANK_IDS = 56;

/**
 * Display-order stat names, as shown in the in-game upgrade panel:
 * Health Regen / Max Health / Body Damage / Bullet Speed / Bullet Penetration / Bullet Damage / Reload / Movement Speed
 */
export const DISPLAY_STATS = ["regen", "maxhp", "body", "bspeed", "pen", "damage", "reload", "move"] as const;
export type StatName = typeof DISPLAY_STATS[number];

/** Display index -> engine Stat enum (the engine stores stats in reverse display order). */
export const displayToStat = (i: number): Stat => (7 - i) as Stat;
export const statByName = (name: StatName): Stat => displayToStat(DISPLAY_STATS.indexOf(name));

/** Parses a "5/7/7/0/0/0/7/7" display-order build into per-Stat target levels. */
export function parseBuild(build: string): number[] {
    const parts = build.split("/").map(n => parseInt(n, 10));
    if (parts.length !== 8 || parts.some(n => !Number.isFinite(n) || n < 0)) throw new Error("Bad build string: " + build);
    const target = new Array(StatCount).fill(0);
    for (let i = 0; i < 8; ++i) target[displayToStat(i)] = parts[i];
    return target;
}

/**
 * Spends available stat points: one point at a time, round-robin over `priority`,
 * never exceeding min(target, limit). Leftover points go to `priority` stats up to their limit.
 */
export class StatAllocator {
    private cursor = 0;
    /** Priority stats first, then every other stat, so a build target is reached even when its stat is not in `priority`. */
    private order: Stat[];
    public constructor(public target: number[], public priority: Stat[]) {
        this.order = [...priority, ...Array.from({ length: StatCount }, (_, i) => i as Stat).filter(s => !priority.includes(s))];
    }

    public spend(camera: CameraEntity) {
        const levels = camera.cameraData.values.statLevels.values;
        const limits = camera.cameraData.values.statLimits.values;
        let guard = 64;
        while (camera.cameraData.values.statsAvailable > 0 && guard-- > 0) {
            let chosen = -1;
            for (let k = 0; k < this.order.length; ++k) {
                const s = this.order[(this.cursor + k) % this.order.length];
                if (levels[s] < Math.min(this.target[s], limits[s])) {
                    chosen = s;
                    this.cursor = (this.cursor + k + 1) % this.order.length;
                    break;
                }
            }
            if (chosen === -1) {
                // targets met: overflow into anything still below its limit, priority stats first
                const order = [...this.priority, ...Array.from({ length: StatCount }, (_, i) => i as Stat)];
                for (const s of order) if (levels[s] < limits[s]) { chosen = s; break; }
            }
            if (chosen === -1) break;
            camera.addStat(chosen as Stat, 1);
            camera.cameraData.statsAvailable -= 1;
        }
    }
}

/** Upstream enum says Landmine = 37, but its definition lives at id 38 in TankDefinitions.json. */
export const LANDMINE_ID = 38;

export type Archetype = "gunner" | "sniper" | "rammer" | "thruster" | "drone" | "trapper";

export const BUILD_BULLET = "0/2/3/7/7/7/7/0";
export const BUILD_RAM = "5/7/7/0/0/0/7/7";
/** Smasher line: max movement like a human player (the old 10/10/10/0/0/0/0/3 left them too slow to catch a Booster). */
export const BUILD_SMASHER = "3/10/10/0/0/0/0/10";
export const BUILD_DRONE = "0/3/0/7/7/7/7/2";
/** Standard glass-cannon build with max movement (the rival's Penta build). Gun, sniper, trap and drone bots
 *  use it instead of their usual build with probability fast_build_frac, so training sees both slow and fast shooters. */
export const BUILD_FAST = "0/0/0/5/7/7/7/7";

/** Archetype and stat build per tank class for scripted bots. Anything unlisted is a "gunner". */
const ARCHETYPES: Partial<Record<number, Archetype>> = {
    [Tank.Sniper]: "sniper", [Tank.Assassin]: "sniper", [Tank.Stalker]: "sniper", [Tank.Ranger]: "sniper",
    [Tank.Hunter]: "sniper", [Tank.Predator]: "sniper", [Tank.Streamliner]: "sniper",
    [Tank.Smasher]: "rammer", [Tank.Spike]: "rammer", [Tank.AutoSmasher]: "rammer", [LANDMINE_ID]: "rammer",
    [Tank.TriAngle]: "thruster", [Tank.Booster]: "thruster", [Tank.Fighter]: "thruster",
    [Tank.Overseer]: "drone", [Tank.Overlord]: "drone", [Tank.Necromancer]: "drone", [Tank.Manager]: "drone",
    [Tank.Factory]: "drone", [Tank.Battleship]: "drone", [Tank.Overtrapper]: "drone",
    [Tank.Trapper]: "trapper", [Tank.MegaTrapper]: "trapper", [Tank.TriTrapper]: "trapper",
    [Tank.GunnerTrapper]: "trapper", [Tank.AutoTrapper]: "trapper",
};

export function archetypeOf(tank: number): Archetype {
    return ARCHETYPES[tank] ?? "gunner";
}

export function defaultBuildFor(tank: number, fast = false): string {
    const a = archetypeOf(tank);
    if (fast && a !== "rammer" && a !== "thruster") return BUILD_FAST;
    if (a === "rammer") return BUILD_SMASHER;
    if (a === "thruster") return BUILD_RAM;
    if (a === "drone") return BUILD_DRONE;
    return BUILD_BULLET;
}

/** Stat priority used when levelling a bot (rammers want body first, shooters want reload/damage). */
export function defaultPriorityFor(tank: number): Stat[] {
    const a = archetypeOf(tank);
    if (a === "rammer" || a === "thruster") return ["body", "maxhp", "move", "reload", "regen"].map(n => statByName(n as StatName));
    return ["reload", "damage", "pen", "bspeed", "maxhp", "body", "move", "regen"].map(n => statByName(n as StatName));
}

/** Opponent classes for scripted bots: the level-45 classes people actually play, plus a few tier-3s. */
export const DEFAULT_OPPONENT_TANKS: number[] = [
    Tank.PentaShot, Tank.Triplet, Tank.SpreadShot, Tank.OctoTank, Tank.TripleTwin, Tank.Sprayer,
    Tank.AutoGunner, Tank.Stalker, Tank.Ranger, Tank.Predator, Tank.Annihilator, Tank.Hybrid,
    Tank.Booster, Tank.Fighter, Tank.Spike, Tank.AutoSmasher, LANDMINE_ID,
    Tank.Overlord, Tank.Manager, Tank.Factory, Tank.Necromancer, Tank.Battleship,
    Tank.MegaTrapper, Tank.TriTrapper, Tank.Overtrapper, Tank.GunnerTrapper,
    Tank.Auto5, Tank.Streamliner, Tank.Skimmer, Tank.Rocketeer, Tank.Destroyer, Tank.Gunner,
];

/** Tanks a bot can be at a given level (FFA): the listed opponents whose level requirement is met. */
export function tanksAvailableAt(level: number, pool: number[]): number[] {
    const ok = pool.filter(id => (getTankById(id)?.levelRequirement ?? 99) <= level);
    return ok.length ? ok : [Tank.Basic];
}

/** Upgrade path (list of tank ids) from Basic to `target`, following each definition's `upgrades` list. */
export function upgradePathTo(target: number): number[] {
    const path: number[] = [];
    const dfs = (id: number): boolean => {
        if (id === target) return true;
        const def = getTankById(id);
        if (!def) return false;
        // diep-rl: also follow headless-only upgrade links (Shotgun, Dual Barrel: TankDefinition.upgradesFrom)
        const hidden = (TankDefinitions as any[]).filter(t => t?.upgradesFrom?.includes(id)).map(t => t.id as number);
        for (const next of [...def.upgrades, ...hidden]) {
            path.push(next);
            if (dfs(next)) return true;
            path.pop();
        }
        return false;
    };
    return dfs(Tank.Basic) ? path : [];
}


/**
 * What a tank class *is*, in numbers that carry over to classes the agent never trained against (e.g. a held-out
 * Penta Shot reads as "5 forward guns, 45 degree spread", between Triplet and Spread Shot).
 *  0 forward gun barrels (|angle| <= 60 deg) / 8      1 forward spread: widest forward gun angle / 90 deg
 *  2 forward bullet damage per volley / 3             3 side/rear gun barrels / 8
 *  4 drone barrels (drone, necro, minion, swarm) / 4  5 trap barrels / 4
 *  6 auto turrets / 5                                 7 smasher body (smasher, spike, landmine, auto smasher)
 *  8 can turn invisible                               9 all barrels / 10
 */
export const TANK_DESC_DIM = 10;
const descCache = new Map<number, Float32Array>();
export function tankDescriptor(id: number): Float32Array {
    let d = descCache.get(id);
    if (d) return d;
    d = new Float32Array(TANK_DESC_DIM);
    const def: any = getTankById(id);
    if (def) {
        const GUN = new Set(["bullet", "rocket", "skimmer"]), DRONE = new Set(["drone", "necrodrone", "minion", "swarm"]);
        let fwd = 0, spread = 0, dmg = 0, side = 0, drones = 0, traps = 0;
        for (const b of def.barrels ?? []) {
            if ((b as any).trigger === "none") continue;   // drawn only, never fires
            let a = Math.abs(((b.angle % (2 * Math.PI)) + 3 * Math.PI) % (2 * Math.PI) - Math.PI); // 0..pi
            const type = b.bullet?.type;
            if (GUN.has(type)) {
                if (a <= Math.PI / 3 + 1e-6) { fwd++; spread = Math.max(spread, a); dmg += b.bullet.damage ?? 1; }
                else side++;
            } else if (DRONE.has(type)) drones++;
            else if (type === "trap") traps++;
        }
        const addon = String(def.postAddon ?? "") + "|" + String(def.preAddon ?? "");
        const turrets = addon.includes("auto5") ? 5 : addon.includes("auto3") ? 3 : (addon.includes("autoturret") || addon.includes("autosmasher")) ? 1 : 0;
        const smasher = /smasher|spike|landmine/.test(addon) ? 1 : 0;
        d.set([fwd / 8, spread / (Math.PI / 2), dmg / 3, side / 8, drones / 4, traps / 4, turrets / 5, smasher,
               def.flags?.invisibility ? 1 : 0, (def.barrels?.length ?? 0) / 10]);
    }
    descCache.set(id, d);
    return d;
}
