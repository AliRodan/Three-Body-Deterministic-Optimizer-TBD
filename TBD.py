# -*- coding: utf-8 -*-
"""
Created on Sat Sep 20 00:41:41 2025

@author: aliro
"""

# tbd.py
from typing import Callable, Sequence, Tuple, Union
import numpy as np

ArrayLike = Union[float, Sequence[float], np.ndarray]

def TBD(
    NumBodies: int,
    MaxCycles: int,
    LowerBound: ArrayLike,
    UpperBound: ArrayLike,
    SpaceDim: int,
    CostFunction: Callable[[np.ndarray], float],
    *,
    chaos_state: float = 0.2,   # seed in (0, 1)
    chaos_control: float = 4.0  # logistic parameter (chaotic regime)
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Three-Body Deterministic Optimizer (TBD) — Python/Numpy.

    Returns
    -------
    BestOrbitValue : float
    BestOrbitVector : (SpaceDim,) ndarray
    OrbitalTrajectory : (MaxCycles,) ndarray
    """

    # ---- 0) Normalize bounds to shape (SpaceDim,) ----
    LB = np.asarray(LowerBound, dtype=float).ravel()
    UB = np.asarray(UpperBound, dtype=float).ravel()
    if LB.size == 1:
        LB = np.full(SpaceDim, LB.item(), dtype=float)
    if UB.size == 1:
        UB = np.full(SpaceDim, UB.item(), dtype=float)
    if LB.size != SpaceDim or UB.size != SpaceDim:
        raise ValueError("LowerBound/UpperBound must each have length SpaceDim.")

    # ---- 1) Logistic chaos state (nested closure) ----
    if not (0.0 < chaos_state < 1.0):
        raise ValueError("chaos_state must be in (0,1).")
    if chaos_control <= 0.0:
        raise ValueError("chaos_control must be > 0.")

    chaos = float(chaos_state)
    control = float(chaos_control)

    def update_chaotic_orbit() -> float:
        """Advance logistic map and return value in (0,1)."""
        nonlocal chaos
        chaos = control * chaos * (1.0 - chaos)
        # guard against hitting exactly 0 or 1 due to FP:
        if chaos <= 0.0:
            chaos = np.nextafter(0.0, 1.0)
        elif chaos >= 1.0:
            chaos = np.nextafter(1.0, 0.0)
        return chaos

    def get_distinct_bodies(i_exclude: int, n_bodies: int, k: int) -> np.ndarray:
        """Select k distinct indices (0..n_bodies-1) using the same chaotic driver, excluding i_exclude."""
        if n_bodies < k + 1:
            raise ValueError(f"Number of bodies must be at least {k+1}, got {n_bodies}.")
        chosen = []
        while len(chosen) < k:
            val = update_chaotic_orbit()
            pos = int(np.floor(val * n_bodies))
            if pos >= n_bodies:
                pos = n_bodies - 1
            if pos != i_exclude and pos not in chosen:
                chosen.append(pos)
        return np.asarray(chosen, dtype=int)

    # ---- 2) Initialize bodies using chaos ----
    BodiesMatrix = np.empty((NumBodies, SpaceDim), dtype=float)
    for i in range(NumBodies):
        for d in range(SpaceDim):
            r = update_chaotic_orbit()
            BodiesMatrix[i, d] = LB[d] + r * (UB[d] - LB[d])

    # Initial evaluation & best
    BestOrbitVector = np.zeros(SpaceDim, dtype=float)
    BestOrbitValue = np.inf
    BodiesCost = np.empty(NumBodies, dtype=float)
    for i in range(NumBodies):
        cost = float(CostFunction(BodiesMatrix[i, :]))
        BodiesCost[i] = cost
        if cost < BestOrbitValue:
            BestOrbitValue = cost
            BestOrbitVector = BodiesMatrix[i, :].copy()

    OrbitalTrajectory = np.empty(MaxCycles, dtype=float)

    # ---- 3) Main orbital loop ----
    for cycle in range(1, MaxCycles + 1):
        GravFactor = cycle / MaxCycles
        freq = update_chaotic_orbit() * SpaceDim  # scalar

        for i in range(NumBodies):
            Xi = BodiesMatrix[i, :]

            # Core components
            OrbDiffA = (BestOrbitVector - Xi)
            OrbDiffB = np.sin(freq * Xi)

            # (A) Newtonian Maneuver
            chaosVar1 = np.full(SpaceDim, update_chaotic_orbit(), dtype=float)
            NewtonianPosition = OrbDiffA + chaosVar1 * OrbDiffB
            NewtonianPosition = np.clip(NewtonianPosition, LB, UB)

            # (B) Lagrangian Maneuver
            idxs = get_distinct_bodies(i_exclude=i, n_bodies=NumBodies, k=2)
            BodyA = BodiesMatrix[idxs[0], :]
            BodyB = BodiesMatrix[idxs[1], :]
            BodyC = BodyA - BodyB

            chaosVar2 = np.full(SpaceDim, update_chaotic_orbit(), dtype=float)
            chaosVar3 = np.full(SpaceDim, update_chaotic_orbit(), dtype=float)
            chaosVar4 = np.full(SpaceDim, update_chaotic_orbit(), dtype=float)

            LagrangianPosition = (
                Xi
                + (1.0 - chaosVar2) * BodyC
                + GravFactor * (1.0 - chaosVar3) * OrbDiffA
                + GravFactor * (1.0 - chaosVar4) * OrbDiffB
            )
            LagrangianPosition = np.clip(LagrangianPosition, LB, UB)

            # Evaluate both
            NewtonianCost = float(CostFunction(NewtonianPosition))
            LagrangianCost = float(CostFunction(LagrangianPosition))

            if NewtonianCost < LagrangianCost:
                CandidatePos, CandidateCost = NewtonianPosition, NewtonianCost
            else:
                CandidatePos, CandidateCost = LagrangianPosition, LagrangianCost

            # Greedy replacement & global best update
            if CandidateCost < BodiesCost[i]:
                BodiesMatrix[i, :] = CandidatePos
                BodiesCost[i] = CandidateCost
                if CandidateCost < BestOrbitValue:
                    BestOrbitValue = CandidateCost
                    BestOrbitVector = CandidatePos.copy()

        OrbitalTrajectory[cycle - 1] = BestOrbitValue

    return BestOrbitValue, BestOrbitVector, OrbitalTrajectory
