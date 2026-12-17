/** IPs banned until restart. Split out of index.ts so the engine can be imported headless. */
export const bannedClients = new Set<string>();
