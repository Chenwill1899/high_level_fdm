# IsaacLab adapter

This directory is intentionally kept separate from `hfdm_core`.

Expected responsibilities:

1. Run the black-box locomotion policy in simulation.
2. Sample high-level velocity commands `[vx, vy, wz]` using time-correlated random sequences and later MPPI-generated sequences.
3. Record episode arrays in the common schema:
   - `states [T,3]`: world SE(2) base pose.
   - `twists [T,3]`: measured base velocity in body frame.
   - `commands [T,3]`: high-level command sent to the locomotion policy.
   - `maps [T,C,H,W]`: local height/cost/traversability patch centered on the base.
   - `risks [T,K]`: collision, high_cost, stuck, tracking_failure, untraversable, any.
4. Save each episode as `.npz` by calling `hfdm.data.episode.Episode.save`.

Keep IsaacLab-specific imports out of the core package so training and MPPI evaluation can run without IsaacSim.
