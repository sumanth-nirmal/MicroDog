// Arena size and the names arena.js expects. MicroDog version: the arena is
// 5.4 m wide instead of 3 m (a longer robot, and it carries things across
// it), and everything about a robot moved to public/robots/<id>/robot.json.
export const ARENA_HALF = 2.7; // inner half-size, m: room to run
export const RINK_HALF = 6.9; // the skating rink
export const ARENA_WALL_H = 0.25;
export const ARENA_WALL_T = 0.05;
export const GRID_SECTION = 0.6; // m; an odd count across the arena: a true middle cell
// arena.js can displace the floor with these bumps; they stay flat here (uTopoScale 0).
export const RELIEF_BUMPS = [[0, 0, 0, 1]];
