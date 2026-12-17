/*
    diep-rl headless layer. Licensed AGPL-3.0 like the rest of diepcustom.

    Target-relative aim (cfg.aim_relative). The aim action is an offset from the direction of the nearest enemy
    tank on the agent's screen, not an absolute world direction. "Aim at it" is then always the same action, fine
    steps near 0 let it lead a moving target, and coarse steps further out still let it shoot anything else (drones,
    rockets) or fire backwards for the recoil. With no enemy tank on screen the offset turns from its last aim.
*/

import TankBody from "../Entity/Tank/TankBody";
import { WorldSnapshot, viewHalfExtents } from "./Observation";
import type { HeadlessPlayer } from "./Player";

/** The 24 aim actions in relative mode, degrees from the nearest enemy tank (positive = clockwise on screen). */
export const AIM_OFFSETS_DEG = [0, 3, -3, 6, -6, 10, -10, 15, -15, 21, -21, 28, -28, 38, -38, 50, -50, 70, -70,
                                100, -100, 140, -140, 180];

/** Direction (radians) from the player to the nearest enemy tank on its screen, or null if there is none.
 *  Same visibility rule as the observation's tank list. */
export function nearestEnemyAngle(world: WorldSnapshot, player: HeadlessPlayer): number | null {
    const tank = player.tank;
    if (!tank) return null;
    const px = tank.positionData.values.x, py = tank.positionData.values.y;
    const team = tank.relationsData.values.team;
    const [hw, hh] = viewHalfExtents(player);
    let best = Infinity, ang: number | null = null;
    for (const t of world.tanks as TankBody[]) {
        if (t === tank || t.relationsData.values.team === team || t.styleData.values.opacity <= 0) continue;
        const dx = t.positionData.values.x - px, dy = t.positionData.values.y - py, s = t.physicsData.values.size;
        if (Math.abs(dx) >= hw + s || Math.abs(dy) >= hh + s) continue;
        const d = dx * dx + dy * dy;
        if (d < best) { best = d; ang = Math.atan2(dy, dx); }
    }
    return ang;
}

/** World aim angle for an aim action. Absolute mode: aim / nAim of a full turn. Relative mode: offset from base
 *  (the nearest enemy tank's direction), or from lastAngle when no enemy tank is on screen. */
export function aimAngle(relative: boolean, aim: number, nAim: number, base: number | null, lastAngle: number): number {
    if (!relative) return (aim / nAim) * Math.PI * 2;
    return (base ?? lastAngle) + (AIM_OFFSETS_DEG[aim] ?? 0) * Math.PI / 180;
}
