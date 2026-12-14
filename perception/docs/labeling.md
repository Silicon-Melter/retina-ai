# Labeling rules (camera 1654, view B)

These rules define the ground truth for the pass bar: queue length per lane within 2 vehicles at P90. Read them before your first frame, and raise a case they don't cover rather than guessing. The frames show faces and plates (PDPA): label only on the machine that holds the data, and don't copy, photograph or share frames.

## What you see

Each frame is shown 3x enlarged with the 4 approach lanes outlined in yellow and the stop line in red.
- Lanes are numbered **1-4 from left to right as seen in the image**. Lane 4 is the kerb lane.
- Each lane outline runs from the near edge of the crosswalk (bottom) to about 100 m up the road (top).
- The painted motorcycle box and the crosswalk are inside the outlines, because motorcycles stop there too.
- Vehicles drive toward the camera, so a vehicle's **front** is the part nearest the bottom of the image.

## Project 1: queue counts (all 500 frames)

For each lane, fill in two numbers.

- **queue_len:** the number of vehicles in the queue.
  1. Start at the stop line. Vehicles past the stop line (in the motorcycle box or on the crosswalk) are at the front of the queue.
  2. Walk back up the lane, vehicle by vehicle.
  3. The queue ends at the first gap longer than **one car length** (as long as a car looks at that spot in the image), from the back of one vehicle to the front of the next.
  4. If no vehicle is within one car length of the stop line, queue_len is 0.
  - Count by spacing only, even when the light is green and the vehicles are moving: from one frame we can't tell.
- **motorcycles:** how many of the queue_len vehicles are motorcycles.

**Which lane a vehicle is in:** the lane that holds the middle of its front.
- A motorcycle on a lane line belongs to the lane its front wheel is in.
- A vehicle whose front is outside all 4 outlines isn't counted.

**What counts as one vehicle:** car, pickup, van, taxi, tuk-tuk and songthaew count as cars; bus; truck; motorcycle (rider included).
- Each counts as 1.
- A motorcycle with 2 people on it is 1.

**Not in the queue:** vehicles parked or stopped at the kerb (taxis waiting, food stalls), and people walking.

**Hidden vehicles:**
- Count a vehicle you can see is there, even if partly hidden.
- Don't guess at vehicles you can't see. A gap you can't see into ends the queue.

**Per frame:**
- **rain:** yes when the road is wet or rain is visible.
- **estimated:** tick it when the queue is too dense to count exactly (e.g. an evening jam), and give your best estimate. Don't skip these frames: the report scores the gate with and without them.
- **Skip button:** press Label Studio's Skip when the frame is unusable (camera moving, frozen, blurred, a different view).
- Empty fields: an empty motorcycles box counts as 0, and an empty total counts as the motorcycle number. So leave an empty lane blank, and when the queue is only motorcycles you can fill in just the motorcycles box.

## Project 2: boxes (200 frames)

The boxes are only for finding which vehicles the detector misses. They are not the pass bar.
- Draw a tight box around every vehicle whose front is inside one of the 4 lane outlines, and label it car, motorcycle, bus or truck, using the same classes as above.
- Frames come pre-filled with the detector's guesses. Delete wrong boxes, fix loose ones and add missing ones. Don't trust the pre-fill: it still misses about half the motorcycles, adds some false ones, and sometimes calls a pickup a truck (change the label rather than redrawing).
- For a motorcycle, the box covers both the bike and the rider.

## Order

Use the **Label All Tasks** button: tasks come in random order, so stopping early still covers every time of day.

With one annotator (as of 2026-10-22), the projects go in this order:
1. **1654 queue**, all 500 frames: this is the gate.
2. **1654 boxes**, 200 frames: needed only to diagnose misses.
3. **1654 queue, second annotator**, 50 frames: by a second person when one joins. If nobody has joined by the time 1 and 2 are done, the same person labels it, at least 3 days after their first pass and without looking at their earlier answers. That only measures self-consistency, and the report says so.

## Double labeling

- Frames marked double are labeled by two people separately. Don't look at each other's answers.
- After the first pass, the 90th-percentile disagreement in queue_len per lane must be at most 1 vehicle.
- If it isn't, the cases you disagree on are discussed, these rules are tightened, and the double frames are relabeled.
