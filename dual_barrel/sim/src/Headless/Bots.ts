/*
    diep-rl headless layer. Licensed AGPL-3.0 like the rest of diepcustom.

    Scripted opponents. They read the engine state directly but only within their own screen,
    and their decisions go through the same latency queue as the policy's.
*/

import type GameServer from "../Game";
import ObjectEntity from "../Entity/Object";
import TankBody from "../Entity/Tank/TankBody";
import Drone from "../Entity/Tank/Projectile/Drone";
import { Archetype, archetypeOf } from "./Tanks";
import { WorldSnapshot, viewHalfExtents } from "./Observation";
import type { HeadlessPlayer } from "./Player";

/** A decision: movement direction (unit or zero), world-space mouse point, fire. */
export interface Decision {
    mx: number; my: number;
    aimX: number; aimY: number;
    fire: boolean;
}

export class BotBrain {
    public archetype: Archetype;
    private strafe = Math.random() < 0.5 ? 1 : -1;
    private strafeTicks = 0;
    private wander: { x: number, y: number } | null = null;
    private lastSeen: { x: number, y: number, age: number } | null = null;
    /** Per-decision probabilities, set from skill: unskilled bots rarely shoot and often stand around. */
    private fireProb = 1;
    private moveProb = 1;
    /** Drone classes only: hide behind its own drones / minions (keep them between itself and the target)
     *  instead of strafing at range. Added after a human Factory beat the agent 5-1 by doing exactly this. */
    public screens = false;
    /** Shooters' temperament, a third each: aggressive = fights at about half its usual distance and strafes less;
     *  passive = fights from 1.5x as far and backs well off once below half health; balanced = as before. */
    public style: "aggressive" | "balanced" | "passive" = "balanced";

    public constructor(
        tankId: number,
        /** Aim error, radians (standard deviation). */
        public aimNoise: number,
        /** Preferred fighting distance for shooters. */
        public prefDist: number,
        /** Whether the bot dodges incoming bullets. */
        public dodges: boolean,
    ) {
        this.archetype = archetypeOf(tankId);
    }

    /**
     * skill in [0, 1]: 0 = barely shoots, wanders, aims ~30 degrees off, never dodges; 1 = full-strength bot
     * (lead aim, dodging, holds range). The trainer raises skill as the agent starts winning.
     */
    public static random(tankId: number, skill = 1, force: { style?: "aggressive" | "balanced" | "passive", screens?: boolean } = {}): BotBrain {
        const a = archetypeOf(tankId);
        const base = a === "sniper" ? 1300 : a === "drone" ? 750 : a === "trapper" ? 550 : 650;
        const s = Math.max(0, Math.min(1, skill));
        const b = new BotBrain(tankId, 0.02 + Math.random() * 0.13 + (1 - s) * 0.5,
                               base * (0.75 + Math.random() * 0.5), Math.random() < 0.7 * s);
        b.fireProb = 0.1 + 0.9 * s;
        b.moveProb = 0.3 + 0.7 * s;
        b.screens = a === "drone" && (force.screens ?? Math.random() < 0.5 * s);   // half of full-strength drone bots
        if (a !== "rammer" && a !== "thruster") {
            const u = Math.random();
            b.style = force.style ?? (u < 1 / 3 ? "aggressive" : u < 2 / 3 ? "balanced" : "passive");
            if (b.style === "aggressive") b.prefDist *= 0.55;
            // passive: further out, but stays inside its own screen (half-height ~1220 at level 45), or it loses the target
            if (b.style === "passive") b.prefDist = Math.max(b.prefDist, Math.min(1050, b.prefDist * 1.5));
        }
        return b;
    }

    public decide(game: GameServer, world: WorldSnapshot, me: HeadlessPlayer, tickDelta: number): Decision {
        const tank = me.tank!;
        const px = tank.positionData.values.x, py = tank.positionData.values.y;
        const team = tank.relationsData.values.team;
        const [hw, hh] = viewHalfExtents(me);
        const visible = (e: ObjectEntity) =>
            Math.abs(e.positionData.values.x - px) < hw && Math.abs(e.positionData.values.y - py) < hh;

        // nearest visible enemy tank, else nearest visible shape to farm
        let target: ObjectEntity | null = null;
        let best = Infinity;
        for (const t of world.tanks) {
            if (t === tank || t.relationsData.values.team === team || t.styleData.values.opacity <= 0 || !visible(t)) continue;
            const d = (t.positionData.values.x - px) ** 2 + (t.positionData.values.y - py) ** 2;
            if (d < best) { best = d; target = t; }
        }
        const fighting = target !== null;
        // memory: after losing sight of its target, keep going for it (and shooting where it was) for MEMORY_TICKS
        if (fighting) this.lastSeen = { x: target!.positionData.values.x, y: target!.positionData.values.y, age: 0 };
        else if (this.lastSeen) this.lastSeen.age += tickDelta;
        const chasing = !fighting && this.lastSeen !== null && this.lastSeen.age < MEMORY_TICKS;
        if (!target) {
            for (const s of world.shapes) {
                if (!visible(s)) continue;
                const d = (s.positionData.values.x - px) ** 2 + (s.positionData.values.y - py) ** 2;
                if (d < best) { best = d; target = s; }
            }
        }

        let mx = 0, my = 0, aimX = px + 100, aimY = py, fire = false;

        if (chasing) {
            const ls = this.lastSeen!;
            const dx = ls.x - px, dy = ls.y - py, n = Math.hypot(dx, dy) || 1;
            mx = dx / n; my = dy / n;
            aimX = ls.x; aimY = ls.y;
            fire = this.archetype !== "rammer";
        } else if (target) {
            const tx = target.positionData.values.x, ty = target.positionData.values.y;
            const dx = tx - px, dy = ty - py;
            const dist = Math.sqrt(dx * dx + dy * dy) || 1;
            const ux = dx / dist, uy = dy / dist;

            // lead the target: bullets travel at ~bulletAccel units/tick; rammers lead with their own top speed
            const projSpeed = this.archetype === "rammer" || this.archetype === "thruster"
                ? Math.max(5, tank.cameraEntity.cameraData.values.movementSpeed * 10)
                : Math.max(5, tank.barrels[0]?.bulletAccel ?? 20);
            const [lx, ly] = intercept(dx, dy, target.velocity.x - tank.velocity.x, target.velocity.y - tank.velocity.y, projSpeed);
            let ang = Math.atan2(ly, lx) + gauss() * this.aimNoise;
            const aimDist = this.archetype === "drone" ? dist : 400;
            aimX = px + Math.cos(ang) * aimDist;
            aimY = py + Math.sin(ang) * aimDist;
            fire = true;

            if (this.archetype === "rammer" || this.archetype === "thruster") {
                // charge through the predicted position; thrusters fire to boost forward
                const n = Math.hypot(lx, ly) || 1;
                mx = lx / n; my = ly / n;
                fire = this.archetype === "thruster" || !fighting;
            } else if (fighting && this.screens && this.screenMove(world, tank, tx, ty)) {
                mx = this.screenDir[0]; my = this.screenDir[1];
            } else if (fighting) {
                // hold preferred distance and strafe around the target
                this.strafeTicks -= tickDelta;
                if (this.strafeTicks <= 0) {
                    this.strafeTicks = 25 + Math.random() * 75;
                    if (Math.random() < 0.5) this.strafe *= -1;
                }
                let radial = dist > this.prefDist + 100 ? 1 : dist < this.prefDist - 100 ? -1 : 0;
                const hurt = tank.healthData.values.health < 0.5 * tank.healthData.values.maxHealth;
                if (this.style === "passive" && hurt) radial = dist < Math.min(1150, this.prefDist + 400) ? -1 : 0;   // back off to heal, still in view
                const side = this.style === "aggressive" ? 0.4 : 0.8;
                mx = ux * radial + -uy * this.strafe * side;
                my = uy * radial + ux * this.strafe * side;
            } else {
                // farming: drift towards the shape but don't ram it
                const radial = dist > 350 ? 1 : dist < 200 ? -1 : 0;
                mx = ux * radial; my = uy * radial;
            }
        } else {
            // nothing in view: wander
            if (!this.wander || Math.hypot(this.wander.x - px, this.wander.y - py) < 200) {
                const a = game.arena.arenaData.values;
                this.wander = { x: a.leftX + Math.random() * (a.rightX - a.leftX), y: a.topY + Math.random() * (a.bottomY - a.topY) };
            }
            mx = this.wander.x - px; my = this.wander.y - py;
        }

        // dodge the most dangerous incoming projectile
        if (this.dodges && this.archetype !== "rammer") {
            let worst = Infinity, dodgeX = 0, dodgeY = 0;
            const mySize = tank.physicsData.values.size;
            for (const p of world.projectiles) {
                if (p.relationsData.values.team === team || !visible(p)) continue;
                const dx = p.positionData.values.x - px, dy = p.positionData.values.y - py;
                const rvx = p.velocity.x - tank.velocity.x, rvy = p.velocity.y - tank.velocity.y;
                const vv = rvx * rvx + rvy * rvy;
                if (vv < 1) continue;
                const tca = -(dx * rvx + dy * rvy) / vv;
                if (tca < 0 || tca > 20) continue;
                const cx = dx + rvx * tca, cy = dy + rvy * tca;
                const miss = Math.hypot(cx, cy);
                if (miss > mySize + p.physicsData.values.size + 30) continue;
                if (tca < worst) {
                    worst = tca;
                    // step away from the closest-approach point, perpendicular to the projectile path
                    const n = Math.hypot(cx, cy);
                    if (n > 1e-3) { dodgeX = -cx / n; dodgeY = -cy / n; }
                    else { const m = Math.sqrt(vv); dodgeX = -rvy / m; dodgeY = rvx / m; }
                }
            }
            if (worst < Infinity) { mx = dodgeX; my = dodgeY; }
        }

        // stay off the walls, except a rammer chasing a tank (it should pin a target against the wall, not stop 300 short)
        const a = game.arena.arenaData.values;
        const margin = (this.archetype === "rammer" || this.archetype === "thruster") && fighting ? 0 : 300;
        if (px - a.leftX < margin) mx += 1;
        if (a.rightX - px < margin) mx -= 1;
        if (py - a.topY < margin) my += 1;
        if (a.bottomY - py < margin) my -= 1;

        if (fire && Math.random() > this.fireProb) fire = false;
        if (Math.random() > this.moveProb) { mx = 0; my = 0; }
        const n = Math.hypot(mx, my);
        if (n > 1e-6) { mx /= n; my /= n; } else { mx = 0; my = 0; }
        return { mx, my, aimX, aimY, fire };
    }

    private screenDir: [number, number] = [0, 0];

    /** Screening: move to stand behind its own drones as seen from the target (tx, ty). False if it has fewer than 2 drones out. */
    private screenMove(world: WorldSnapshot, tank: TankBody, tx: number, ty: number): boolean {
        let n = 0, cx = 0, cy = 0;
        for (const p of world.projectiles) {
            if (!(p instanceof Drone) || p.relationsData.values.owner !== tank) continue;
            cx += p.positionData.values.x; cy += p.positionData.values.y; ++n;
        }
        if (n < 2) return false;
        cx /= n; cy /= n;
        const ax = cx - tx, ay = cy - ty, an = Math.hypot(ax, ay) || 1;       // target -> drones, continued past them
        const gx = cx + ax / an * SCREEN_BEHIND, gy = cy + ay / an * SCREEN_BEHIND;
        const px = tank.positionData.values.x, py = tank.positionData.values.y;
        const dx = gx - px, dy = gy - py, dn = Math.hypot(dx, dy);
        this.screenDir = dn > 60 ? [dx / dn, dy / dn] : [0, 0];
        return true;
    }
}

/** How long a bot keeps chasing (and shooting at) the place it last saw its target, in ticks (3 s). */
const MEMORY_TICKS = 75;

/** Where a screening drone bot moves: SCREEN_BEHIND units behind the middle of its drones, on the far side from the target. */
const SCREEN_BEHIND = 250;

/** Direction to aim so a projectile of speed `s` meets a target at relative pos (dx,dy) moving at (vx,vy). */
function intercept(dx: number, dy: number, vx: number, vy: number, s: number): [number, number] {
    const a = vx * vx + vy * vy - s * s;
    const b = 2 * (dx * vx + dy * vy);
    const c = dx * dx + dy * dy;
    let t = -1;
    if (Math.abs(a) < 1e-6) t = b !== 0 ? -c / b : -1;
    else {
        const disc = b * b - 4 * a * c;
        if (disc >= 0) {
            const r = Math.sqrt(disc);
            const t1 = (-b - r) / (2 * a), t2 = (-b + r) / (2 * a);
            t = Math.min(t1, t2) > 0 ? Math.min(t1, t2) : Math.max(t1, t2);
        }
    }
    if (t <= 0 || t > 200) return [dx, dy];
    return [dx + vx * t, dy + vy * t];
}

function gauss() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
