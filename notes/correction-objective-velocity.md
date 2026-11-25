# The correction objective as a velocity penalty, and PP's split

Note of 2026-11-25 (the user's observation, with an analysis).

## The expansion

Solving the correction of the constrained integrator (Sec. 5.2) as the joint dual with sites and
targets at the prediction q' = q^k + dt v^k, the objective at the solution expands as

    sum_i int_{C_i} |x - q^{k+1}_i|^2 dx  +  sum_i Vbar_i |q^{k+1}_i - q'_i|^2 ,

the quantization error of the new cells plus the squared correction. With the velocity
v^{k+1} = (q^{k+1} - q^k) / dt, the second term is

    sum_i Vbar_i |q^{k+1}_i - q'_i|^2 = dt^2 sum_i Vbar_i |v^{k+1}_i - v^k_i|^2 :

a penalty that makes the new velocity as close as possible to the current one, subject to the
constraints. (In Sec. 5.2 the correction is restricted to the scaled normal at q^k, so this
objective does not select the solution, which is fixed by the correction equation; it does when
the correction is allowed to leave the normal.)

## A reading of Power Particles' split (the user's)

All three steps of a Power Particles step act on the two terms of this objective, i.e. on the
transport cost sum_i int_{C_i} |x - q_i|^2 dx, starting from a partition with the prescribed
volumes:
1. **Velocity.** The velocity minimizes the second term, dt^2 sum_i Vbar_i |v_i - v^k_i|^2,
   subject to keeping the volumes (to first order, with the weights of the current partition
   frozen): PP's pressure projection.
2. **Sites.** For the fixed partition, the transport cost over the sites is minimized by the
   centroids, since sum_i int_{C_i} |x - q_i|^2 = Q + sum_i Vbar_i |c_i - q_i|^2: moving the sites to
   the centroids minimizes the first term (a Lloyd step); the advection then adds dt v, so the
   new sites are c + dt v.
3. **Weights.** For the new sites, restoring the volumes minimizes the same transport cost over
   the partitions with the prescribed volumes: the volume dual F.
Steps 2 and 3 are one sweep of the alternating minimization of Lloyd's algorithm with volume
constraints, interleaved with the velocity step and the advection. This is also why PP is not
symplectic: an alternating minimization contracts, and a contraction of the positions cannot be
symplectic (Liouville; notes/investigation-detached.md).

## The caveat: which constraint

PP's projection is onto D v = 0, D = dV/dq at frozen weights: one constraint per cell (n), with
the pressures as multipliers. In our formulation the weights are free, so the volumes put no
constraint on the velocities; the constraint is that the particles stay realizable centroids,
of codimension d + 1 + b, with the gauge (s, t, s_B) as multipliers. The minimal-velocity-change
reading therefore gives PP's pressure projection only if the volumes are held by frozen weights
(the setting of notes/investigation-detached.md, where the projection is RATTLE's velocity step);
in our formulation it gives the removal of the normal components of the velocity only.
