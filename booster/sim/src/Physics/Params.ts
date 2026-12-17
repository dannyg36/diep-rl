/**
 * Per-game physics multipliers used for domain randomization (diep-rl addition).
 * Every factor is 1.0 by default, which reproduces stock diepcustom behaviour exactly.
 */
export interface PhysicsParams {
    /** Scales velocity damping per tick (stock 0.1). Bullet top speed is kept, tank top speed changes. */
    friction: number;
    /** Scales tank movement acceleration. */
    moveSpeed: number;
    /** Scales barrel recoil (Booster/Tri-Angle thrust comes from this). */
    recoil: number;
    /** Scales bullet acceleration / speed. */
    bulletSpeed: number;
    /** Scales bullet damage. */
    bulletDamage: number;
    /** Scales bullet health (penetration). */
    bulletHealth: number;
    /** Scales bullet lifetime (range). */
    bulletLife: number;
    /** Scales tank body damage. */
    bodyDamage: number;
    /** Scales reload time (>1 = slower firing). */
    reload: number;
    /** Scales collision knockback. */
    knockback: number;
    /** Scales passive health regeneration. */
    regen: number;
}

export const PHYSICS_KEYS: (keyof PhysicsParams)[] = [
    "friction", "moveSpeed", "recoil", "bulletSpeed", "bulletDamage", "bulletHealth",
    "bulletLife", "bodyDamage", "reload", "knockback", "regen"
];

export function defaultPhysicsParams(): PhysicsParams {
    return {
        friction: 1, moveSpeed: 1, recoil: 1, bulletSpeed: 1, bulletDamage: 1, bulletHealth: 1,
        bulletLife: 1, bodyDamage: 1, reload: 1, knockback: 1, regen: 1
    };
}
