/**
 * Optional measurement hooks the headless env sets; null (no cost) everywhere else, including the live server.
 * fire: every bullet right after it is created. hit: after every damaging collision (each side once).
 */
export const ShotHooks: {
    fire: ((bullet: any) => void) | null;
    hit: ((attacker: any, target: any) => void) | null;
} = { fire: null, hit: null };
