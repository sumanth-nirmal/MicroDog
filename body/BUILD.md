# MicroDog build guide: two Micro Ducks + a printed coat (two halves)

Status: coat v11 (18 Dec 2026), checked in simulation against Pollen's published meshes. Yet to be tested on a real robot.
v11 change: the rear of the coat is arched like the front and has a rounded window over each rear thigh, so the walking rear legs don't brush it. The 4 rear-most screws are now flat-head, flush with the coat.

## What you need
- 2 complete Pollen Micro Ducks, each with its own NP-F550 battery.
- The printed coat, two halves: `spine_left.stl` and `spine_right.stl`.
  - Each half is 224 x 40 x 48 mm and about 28 g of PLA. It fits the Dremel 3D45, Bambu A1/P1/X1 and Prusa MK4.
  - Print it open edge down, as exported, with tree supports (they sit inside the coat), PLA at 0.2 mm, 3 walls and a 5 mm brim. White matches the duck shells.
- 8 screws to replace the top 2 shell side screws on each side of each duck, all **4 mm longer** than stock:
  - 4 for the front and middle holes: the same screw type as stock (M2.5 class into the 2.2 mm pilot). Example: stock M2.5 x 8 becomes M2.5 x 12.
  - 4 for the rear-most holes (the back of the rear duck, both sides): **flat-head, 90-degree countersunk** M2.5 (ISO 10642 / DIN 7991 or ISO 7046), same length rule (stock M2.5 x 8 becomes M2.5 x 12 countersunk). Their heads sit flush so the rear thighs can swing past.
- 1 Dynamixel 3-pin cable, about 180 mm, to link the two halves.

## Mechanical assembly
1. Rear duck: take off its head and neck. The coat covers the empty neck hole.
2. Stand both ducks facing forward, one behind the other, with hip axes 124 mm apart.
3. On each duck, remove the top 2 shell side screws on each side (8 in total).
4. Run the link cable between the ducks before closing the coat.
5. Slide each coat half straight in from its side. Its 4 round bosses drop into the shells' screw counterbores. A one-piece part can't be fitted, which is why the coat is split.
6. Fit the 8 longer screws, the 4 countersunk ones in the rear-most holes. If the printed holes are tight, open them with a 3 mm drill.
7. The power buttons stay reachable through holes in the coat, the batteries still drop out underneath, and the slot in the waist is the carry handle.

## Wiring
- **One brain:** the front duck's Radxa board drives all 25 motors.
  - Unplug the rear duck's board from its servo bus.
  - Unplug the rear duck's IMU board too, so the bus has only one ID 200.
- **Two batteries:** each battery powers its own half.
  - The link cable carries **data + GND only**: pull its VDD pin out of the connector.
  - Never connect the two packs' VDD together.
- **New motor IDs:** give the rear duck's leg servos new IDs (e.g. 40-44 and 50-54) before linking the buses.

## Firmware (pollen-robotics/microduck, Rust)
- Change NUM_JOINTS from 15 to 25.
- Add the new motor ID table and the default pose.
- Change the policy input/output sizes.
- Add a battery readout for each half.
- Add 4-leg odometry.

## Known limits (training must respect them)
- Checked in simulation against the coat mesh: stand, crouch, bow, sit, the planned animations, pick/fetch and skating with steering up to 0.35 rad are all clear.
- Legs touch the coat only at |hip_pitch| of about 0.9 rad or more, well past walking.
- A few extreme head poses (looking far up while bowing) touch the coat; no planned move uses them.
- Simulation collision boxes: spine_collision, spine_shoulder/hips/tail_collision, spine_chest_left/right_collision.
