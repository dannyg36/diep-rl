/*
    diep-rl headless layer. Licensed AGPL-3.0 like the rest of diepcustom.

    A player slot without a websocket: owns a camera + tank and writes Inputs directly.
*/

import type GameServer from "../Game";
import TankBody from "../Entity/Tank/TankBody";
import LivingEntity from "../Entity/Live";
import AbstractShape from "../Entity/Shape/AbstractShape";
import { CameraEntity } from "../Native/Camera";
import { Entity, EntityStateFlags } from "../Native/Entity";
import { Inputs } from "../Entity/AI";
import { InputFlags, Stat, StatCount, Tank } from "../Const/Enums";
import { getTankById } from "../Const/TankDefinitions";
import { StatAllocator } from "./Tanks";

export interface SpawnOptions {
    level: number;
    /** Tanks to upgrade through, in order, as soon as the level allows (e.g. Flank Guard -> Tri-Angle -> Booster). */
    path: number[];
    /** Target stat levels indexed by engine Stat. */
    build: number[];
    priority: Stat[];
    x: number;
    y: number;
    name: string;
}

export class HeadlessPlayer {
    public camera: CameraEntity | null = null;
    public tank: TankBody | null = null;
    public inputs: Inputs = new Inputs();
    /** Tank kills since spawn. */
    public kills = 0;

    private path: number[] = [];
    private allocator: StatAllocator | null = null;

    /** Damage taken this life, by what dealt it (for analysis/videos). */
    public damageTaken = { ram: 0, bullet: 0, shape: 0, other: 0 };
    /** Body-to-body collisions with other tanks this life, and how many this tank started
     *  (it was closing in faster than the other tank at first contact). */
    public contacts = 0;
    public contactsInitiated = 0;
    private lastRamTick = -100;

    public constructor(public game: GameServer) {}

    public spawn(opts: SpawnOptions) {
        const game = this.game;
        this.inputs = new Inputs();
        this.kills = 0;
        this.path = opts.path.slice();
        this.allocator = new StatAllocator(opts.build, opts.priority);

        // Mirrors ClientCamera's constructor + Client.createAndSpawnPlayer, minus the socket.
        const camera = this.camera = new CameraEntity(game);
        camera.cameraData.values.respawnLevel = camera.cameraData.values.level = camera.cameraData.values.score = 1;
        camera.cameraData.values.FOV = 0.35;
        camera.relationsData.values.team = camera;
        camera.cameraData.values.statsAvailable = 0;
        for (let i = 0; i < StatCount; ++i) camera.cameraData.values.statLevels.values[i] = 0;

        const tank = this.tank = new TankBody(game, camera, this.inputs);
        camera.cameraData.player = camera.relationsData.owner = camera.relationsData.parent = tank;
        tank.setTank(Tank.Basic);
        tank.nameData.values.name = opts.name;
        camera.setLevel(Math.max(1, Math.min(45, Math.round(opts.level))));
        camera.entityState = EntityStateFlags.needsCreate | EntityStateFlags.needsDelete;

        tank.positionData.values.x = opts.x;
        tank.positionData.values.y = opts.y;

        this.damageTaken = { ram: 0, bullet: 0, shape: 0, other: 0 };
        this.contacts = 0;
        this.contactsInitiated = 0;
        this.lastRamTick = -100;
        const receive = tank.receiveDamage.bind(tank);
        tank.receiveDamage = (source: LivingEntity, amount: number) => {
            if (TankBody.isTank(source) && source !== tank) {
                // a new contact if the bodies weren't touching in the last few ticks
                if (game.tick - this.lastRamTick > 6) {
                    this.contacts += 1;
                    const me = tank.positionData.values, op = source.positionData.values;
                    const dx = op.x - me.x, dy = op.y - me.y, n = Math.hypot(dx, dy) || 1;
                    const myClosing = (tank.velocity.x * dx + tank.velocity.y * dy) / n;
                    const theirClosing = -(source.velocity.x * dx + source.velocity.y * dy) / n;
                    if (myClosing >= theirClosing) this.contactsInitiated += 1;
                }
                this.lastRamTick = game.tick;
            }
            const before = tank.healthData.values.health;
            receive(source, amount);
            const lost = Math.max(0, before - Math.max(0, tank.healthData.values.health));
            const kind = TankBody.isTank(source) ? "ram" : AbstractShape.isShape(source) ? "shape"
                : source.relationsData?.values.owner ? "bullet" : "other";
            this.damageTaken[kind] += lost;
        };

        // Count tank kills (bullets forward kills to their tank's onKill).
        const onKill = tank.onKill.bind(tank);
        tank.onKill = (victim: LivingEntity, weapon: LivingEntity) => {
            if (TankBody.isTank(victim) && victim !== tank) this.kills += 1;
            onKill(victim, weapon);
        };

        this.progress();
    }

    public isAlive(): boolean {
        const t = this.tank;
        return !!t && Entity.exists(t) && !t.deletionAnimation && t.healthData.values.health > 0;
    }

    public get level(): number {
        return this.camera ? this.camera.cameraData.values.level : 0;
    }

    public get score(): number {
        return this.tank ? this.tank.scoreData.values.score : 0;
    }

    public healthFrac(): number {
        const t = this.tank;
        if (!t || !this.isAlive()) return 0;
        return t.healthData.values.health / Math.max(1, t.healthData.values.maxHealth);
    }

    /** Upgrades along the path and spends stat points. Call after anything that can change level. */
    public progress() {
        const tank = this.tank, camera = this.camera;
        if (!tank || !camera || !Entity.exists(camera) || !this.isAlive()) return;
        while (this.path.length) {
            const next = this.path[0];
            const def = getTankById(next);
            const cur = getTankById(tank.currentTank);
            if (!def || !cur) { this.path.shift(); continue; }
            if (def.levelRequirement > camera.cameraData.values.level) break;
            if (cur.upgrades.includes(next) || def.upgradesFrom?.includes(tank.currentTank)) tank.setTank(next);
            this.path.shift();
        }
        this.allocator?.spend(camera);
    }

    /**
     * Writes one tick of inputs. Movement is a direction (normalised by the caller, or zero),
     * the mouse is a world-space point. fire: true / 1 holds left click; as a number it is a bit mask,
     * 1 = left click, 2 = right click (Dual Barrel's two cannons).
     */
    public applyInputs(moveX: number, moveY: number, mouseX: number, mouseY: number, fire: boolean | number) {
        if (!this.isAlive()) return;
        const f = fire === true ? 1 : fire === false ? 0 : fire;
        this.inputs.flags = (f & 1 ? InputFlags.leftclick : 0) | (f & 2 ? InputFlags.rightclick : 0);
        this.inputs.mouse.x = mouseX;
        this.inputs.mouse.y = mouseY;
        this.inputs.movement.x = moveX;
        this.inputs.movement.y = moveY;
    }
}
