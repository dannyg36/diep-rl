/*
    diep-rl headless layer. Licensed AGPL-3.0 like the rest of diepcustom.

    An outside controller (for example the rival JavaScript bot in rikhil/) driving one tank.
    It sees what a diep client would see: every visible object on its 1920x1080 screen,
    in screen pixels relative to its camera, plus its own health, level, tank and stats.
    It answers with keys (dx, dy in -1..1), an aim point as a fraction of the half-screen
    (aimX, aimY in -1..1) and fire. This matches the frame format of rikhil/sim/episode.js,
    with no lag. Used only for evaluation and videos, never for training.
*/

import type GameServer from "../Game";
import ObjectEntity from "../Entity/Object";
import { Color, StyleFlags } from "../Const/Enums";
import type { HeadlessPlayer } from "./Player";

export type ExternalAgent = (frame: any) => any;

/** Set by the worker after it imports the controller module: makes one controller per life. */
export const External: { create: ((side: number) => ExternalAgent) | null } = { create: null };

const HALF_W = 960, HALF_H = 540;

export interface ExternalView { frame: any; camX: number; camY: number; zoom: number; }

export function captureFor(game: GameServer, me: HeadlessPlayer, tick: number): ExternalView {
    const camera = me.camera!;
    const c = camera.cameraData.values;
    const self = me.tank!;
    const camX = self.positionData.values.x, camY = self.positionData.values.y;
    const zoom = c.FOV;
    const myTeam = self.relationsData.values.team;
    const entities: any[] = [];
    const inner = game.entities.inner;
    for (let id = 0; id <= game.entities.lastId; ++id) {
        const obj = inner[id] as any;
        if (!obj || obj.hash === 0 || !ObjectEntity.isObject(obj)) continue;
        if (obj.isChild) continue;
        const st = obj.styleData.values;
        if (st.opacity <= 0 || !(st.flags & StyleFlags.isVisible)) continue;
        const pos = obj.positionData.values;
        const x = (pos.x - camX) * zoom, y = (pos.y - camY) * zoom;
        const size = obj.physicsData.values.size * zoom;
        if (Math.hypot(Math.max(0, Math.abs(x) - HALF_W), Math.max(0, Math.abs(y) - HALF_H)) > size) continue;
        let color = st.color;
        if (color === Color.Tank && obj.relationsData.values.team !== myTeam) color = Color.EnemyTank;
        entities.push({ x: Math.round(x), y: Math.round(y), radius: Math.round(size),
                        sides: obj.physicsData.values.sides, color, self: obj === self });
    }
    entities.sort((a, b) => a.x - b.x || a.y - b.y || a.radius - b.radius || a.color - b.color);
    const alive = me.isAlive();
    return {
        camX, camY, zoom,
        frame: {
            tick, alive,
            healthFraction: alive ? Math.round(100 * self.healthData.values.health / self.healthData.values.maxHealth) / 100 : 0,
            level: c.level, score: c.score, tank: c.tank, points: c.statsAvailable,
            stats: Array.from(c.statLevels.values), entities,
            gridX: Math.round(camX * zoom), gridY: Math.round(camY * zoom),
        },
    };
}

/** Turns the controller's answer into world-space inputs, the way a client's keys and mouse would. */
export function toInputs(view: ExternalView, action: any): { mx: number; my: number; aimX: number; aimY: number; fire: boolean } {
    const a = action ?? {};
    let mx = Math.sign(a.dx ?? 0), my = Math.sign(a.dy ?? 0);
    const n = Math.hypot(mx, my);
    if (n > 0) { mx /= n; my /= n; }
    const ax = Math.max(-1, Math.min(1, Number(a.aimX) || 0)), ay = Math.max(-1, Math.min(1, Number(a.aimY) || 0));
    return { mx, my, aimX: view.camX + ax * HALF_W / view.zoom, aimY: view.camY + ay * HALF_H / view.zoom, fire: !!a.fire };
}
